# Implementation plan

Written against `main @ 72d3d37`. Companion to
[architecture.md](architecture.md); read that first.
Revision 5 changes: **new milestone M0** — both load-bearing assumptions
(the residency→hit projection and the chunk re-read penalty) are measurable
with zero transport code on a single host, so they are measured *first*; M6
demoted to conditional (P2 presumed unprofitable per architecture §11, and
possibly subsumed by EP prefill per §3 — explicit keep/drop decision at M0);
pp bench length specified at n≥16 chunks (≥4k tokens); M7 partition tool
takes `max_t` (head KV is context-dependent); OMP risk wording softened
(`GOMP_SPINCOUNT=200000` is spin-then-yield, `:5737`).
Revision 4 changes: M1 takeover tests respecified for HELLO-gated takeover
(+ `COLI_PP_TOKEN`); M4 gains the GREEDY-contract work item (assert/comment
at `pick_tok` call sites); M6 gate signal is heat-mass residency with
`PP_CHUNK_FORCE` (the rev-3 byte-ratio default could never engage on the
target hardware); M7 gains tail usage recording.
Revision 3 changes: M6 gate compares against an identically chunked
single-process reference (byte-identity vs *unchunked* is unachievable by the
engine's own shape-dependent numerics — architecture §11); go/no-go gate gains
a margin and separates tg from pp verdicts; M6 made independent of the tg
verdict; M3 explicitly does **not** wire `step_decode_batch`; M7 gains the
partition-deployment work item and quantified default-mode gates; risk
register adds OMP-spin-vs-network-thread and P2 kernel-shape sensitivity.

Ordering rule: every milestone ends validated per its own gate and
`make check` green before the next starts. No milestone changes default
(env-unset) behavior.

## Milestone M0 — zero-network validation of the two load-bearing assumptions

Both of the design's most expensive assumptions are measurable **on one
existing host, before any transport code exists**. Half a day on the
#136-class machine (or any host with a similar RAM:model ratio) moves the
project's real go/no-go to the front.
**Execution runbook (authoritative for the how): 
[../runbooks/m0-assumption-check.md](../runbooks/m0-assumption-check.md)** —
tool specs (`ROUTE_TRACE`, `sim_expert_cache.py`, `PREFILL_CHUNK`),
calibration gate, measurement matrix, decision tables, and the doc updates
each outcome forces.

**M0(a) — residency→hit projection** (§3 calls it the load-bearing assumption
of *every* gain estimate; it is a one-datapoint extrapolation, 27%→83% hit
projected to 55%→93–97%):
- `ROUTE_TRACE=<file>` **already exists in the engine** (`moe()` writes one
  line per position/layer; now documented in `ENVIRONMENT.md`) — a trace
  preserves *order*, which the `STATS` frequencies lose and LRU simulation
  needs;
- offline simulator (`c/tools/sim_expert_cache.py`, **implemented**): replays
  the trace against pin+LRU at parameterized capacity → predicted hit rate at
  the PP per-host budget (~55%, `--mode pp`) and at EP partitions
  (`--mode ep`); `--mode single` at the traced host's real budget calibrates
  the simulator against the session's measured hit rate before trusting the
  extrapolation.
- Readout: predicted hit ≥93% → §3 stands, proceed. 88–93% → the P1.5
  estimate (~1.15× at 88%, §3 margin note) sits on the ship gate — decide
  whether the tg path is worth building before M2. <88% → rescope EP-first
  (the disk term stays dominant and EP attacks matmul too).

**M0(b) — chunk re-read penalty** (P2's viability): the single-process
test-only chunked-prefill mode (`PREFILL_CHUNK=<tokens>`, 0=off —
**implemented** in `step()`; previously an M6 deliverable, pulled forward
because it needs no network): run chunked-vs-unchunked prefill A/B at
n ∈ {4, 16} on ≥4k-token prompts, warm and cold; the `PROFILO PREFILL` line
reports expert-load counts and pp tok/s side by side. Architecture §11's union arithmetic predicts ~n× re-reads
of non-resident bytes; this measures it.

**M0 exit — the P2 keep/drop decision**, recorded in an issue: combining
M0(b) with the §3 EP-prefill projection (batch-union preserved, ~2× GEMM
parallelism, no ceiling, no re-reads): if EP prefill ≥ P2's measured
best case, **M6 is dropped** — saving the async two-in-flight transport, the
chunked reference mode's maintenance, the cost-model gate, and its
calibration. M0 also finalizes whether PP mode ships at all as a product
mode or only as the P1 test harness (architecture §12 mode exclusivity).

## Milestone M1 — transport + frame codec

New file `c/pp.h` (single header, `st.h`/`grammar.h` style), **POSIX sockets
only** — `compat.h` contains pread/mlock/rename/meminfo shims and nothing
socket-related; the Winsock layer (WSAStartup, SOCKET-vs-fd, closesocket) is
explicit **backlog**, not assumed:

- frame encode/decode with full-length send/recv loops, `TCP_NODELAY`,
  keepalive with explicit parameters (`TCP_KEEPIDLE=30/KEEPINTVL=10/KEEPCNT=3`
  — bare `SO_KEEPALIVE` starts after two idle hours and would be decorative);
- **in-flight-only timeout semantics** (architecture §4/§5): one timer per
  outstanding request keyed to the oldest incomplete `req_id`, reset by that
  request's frames (incl. PROGRESS); idle sessions never time out;
- **HELLO-gated takeover** (§5/§10): displacement only after a fully
  validated HELLO (+ `COLI_PP_TOKEN` when set); bare connects and rejected
  HELLOs leave the live session untouched;
- HELLO three-part identity build/compare, including the **sampled payload
  digest** (per-tensor few-KB samples at name-seeded deterministic offsets);
- no engine knowledge — pure bytes, unit-testable dependency-free.

Tests: `c/tests/test_pp_proto.c` — codec roundtrip over loopback, truncated
frames, oversized `len`, each identity part mismatching independently, token
mismatch, timeout-vs-PROGRESS behavior, **idle session surviving > timeout
with no traffic**, takeover: **valid HELLO displaces a live session; bare
connect and invalid HELLO change nothing** (loopback-realistic — kill on
loopback yields FIN/RST, never a true half-open socket, so these are exactly
the testable properties). Joins `TEST_BINS` (Linux/macOS).

Exit: `make test-c` green; no engine changes.

## Milestone M2 — layer-range loading + tail server loop

`c/glm.c`, all guarded by `COLI_PP_*`:

1. Env parsing in `main()` (`:5714` area). Startup hard-errors: `KV_SLOTS>1`;
   `idx_type[split]!=1` when DSA present (suggest nearest FULL layer, §6).
   Warn-and-force: `DRAFT=0` (until M4), `KVSAVE=0`.
2. `model_init` (`:1425`): skip foreign layers; head keeps `embed`, tail keeps
   `final_norm`/`lm_head`; resident accounting (`:1547`) follows.
3. `kv_alloc` (`:3786`): owned layers only; audit and NULL-guard every
   `for(i<n_layers)` touching `Lc/Rc/Ic` (KV save/load `:4629`ff, CUDA
   shadow `:3790`, Metal register `:3812`, DSA alloc `:3804`).
4. Tail loop: on `COLI_PP_LISTEN` print the READY sentinel (`:4891`
   convention) after load, then accept (with takeover, §10) → HELLO (wipe
   state) → FWD loop: `layers_forward_rows` over `[split,78)`, output head
   per `want`, PROGRESS on slow forwards, reply LOGITS.

Exit: tail handshakes and serves logits for harness-crafted FWD frames in
loopback; head build untouched.

## Milestone M3 — head-side forwarding (P1 end-to-end, internal)

1. `layers_forward_rows` (`:3714`): head stops at `split`.
2. `step` (`:3835`) / `step_all` (`:3850`): one helper
   `pp_remote_tail(x, ids, S, pos_base, want)` replaces the local
   final-norm/lm_head block when PP is active.
   **`step_decode_batch` (`:3865`) is *not* wired**: its ragged per-row KV
   slots/positions are inexpressible in FWD's single `pos_base`, and the path
   is unreachable under PP (`KV_SLOTS>1` rejected at startup). It gets an
   explicit `return NULL` + error log under PP so a future refactor cannot
   silently route ragged batches through a wrong `pos_base`.
3. Dial + HELLO at model-ready; socket failure aborts the turn via `:4129`.

Exit gate (byte-exact, and structured so the §6 bug class cannot pass
silently):

- Loopback vs single-process on the tiny oracle: **TF 32/32 and greedy 20/20
  byte-identical**, at (at least) the first, a middle, and the last
  FULL-indexer layers — **the test derives the split list from the oracle's
  actual indexer map** rather than hardcoding layer numbers, so the positive
  splits are FULL by construction and cannot drift out of sync with the
  `--index-map` used to generate the oracle.
- **DSA selection must actively drop keys during the comparison.** Two traps
  make a naive "DSA on" run vacuous: selection engages only past `index_topk`
  (`:2455`), which a 32-token run never reaches at the real 2048; and under
  `DSA_FORCE=1` with short context, selection keeps *all* keys, so a tail
  falling back to dense produces the *same bytes* and the bug hides.
  Requirements: the tiny oracle is generated with a small `index_topk`
  (e.g. 8) **and an explicit mixed FULL/SHARED indexer map** (an all-FULL
  oracle would make the SHARED-split negative test vacuous — workflow §1);
  the test asserts tail-side `sel active` counters are nonzero.
- Negative tests: split on a SHARED layer refuses startup; a bit-flipped
  model copy (index-identical, payload-different — exercising the *sampled*
  digest) and a mismatched kernel fingerprint refuse HELLO.
- **M3 is not user-shipped**: per the cost model (§3), P1 with MTP off is
  expected to measure below the MTP-on single-host baseline.

## Milestone M4 — MTP over PP (P1.5) + tg go/no-go gate

1. Tail loads the embed replica (~1 GB int8) and the MTP row (`:1470`).
2. FWD carries `ids[S]`; tail runs `mtp_absorb` (`:3841`) for all but the
   last position; **deferred absorb of the last accepted position on next-id
   arrival is normative** (architecture §5).
3. Greedy fast path: tail computes the argmax chain, runs the draft loop,
   piggybacks drafts on LOGITS — no extra round trip. Sampling path: DRAFT
   `{accepted_id, accepted_pos}` → draft ids. Verification = existing
   `want=ALL`; the rejection-sampling contract is unchanged.
   **GREEDY-contract work item:** the flag's purity guarantee (architecture
   §5 — no head-side post-logits filtering; today true because `pick_tok`
   `:4102` is bare argmax and `ban` is sampling-only, but that is a code
   accident) is pinned at the source: an assert/comment at every `pick_tok`
   call site stating that any future greedy-path token filtering must clear
   GREEDY.
4. Exactness: MTP was already not byte-identical to non-speculative greedy
   (#100); the M4 gate is the *same* equivalence the single-process engine
   guarantees — PP+MTP byte-identical to **single-process MTP** with pinned
   deterministic drafts.

**tg go/no-go (PP ship decision):** on the two-Spark pair, warm tg (M4, MTP
on) vs the same-commit **single-host MTP-on** baseline:

- `tg_PP ≥ 1.15 × tg_single` ⇒ PP ships as a user-visible mode (M5 proceeds).
  Parity is not enough — a second machine and its operational complexity are
  not free, so the bar includes a margin.
- Below the margin ⇒ PP stays an internal harness; M5 is deferred (it may be
  revived by the M6 pp verdict below); M7 (EP) proceeds on the M1 transport
  regardless.
- **M6 proceeds regardless of this verdict** — prefill pipelining does not
  depend on speculation, so the pp question is independent of the tg one.
- Decision and raw numbers land in an issue either way.

## Milestone M5 — `coli` CLI integration (conditional, see gates)

Proceeds when the M4 tg gate passes, or later if only the M6 pp gate passes —
in that case PP is exposed as an explicitly prefill-optimized mode with the
measured tg trade-off documented next to the flag.

- `coli pp-serve --model … --pp-listen PORT` (tail, supervised via READY);
- `--pp-peer HOST:PORT` on `chat`/`run`/`serve`;
- `coli plan`/`doctor`: per-host resident/expert/KV bytes for a given split;
  doctor checks peer reachability + HELLO identity;
- docs refresh per `MAINTAINING-DOCS.md`.

## Milestone M6 — P2 chunked prefill (conditional: exists only if the M0 decision kept it)

Entry condition: M0(b) measured the re-read penalty survivable **and** the
§3 EP-prefill comparison did not subsume P2. Otherwise this milestone is
dropped and architecture §11 stands as an archived design note.

- Async two-in-flight FWD in `pp.h`; `PP_CHUNK` (default **256**); the
  **explicit cost-comparison gate** of architecture §11 (overlap saving vs
  `(n−1)×non-resident-bytes` re-read cost, priced with the session's measured
  disk bandwidth and matmul rate — not a residency threshold; the rev 2–4
  signal history is preserved in §11); `PP_CHUNK_FORCE=1` for A/Bs.
- Exactness gate: chunked-PP **byte-identical to the identically chunked
  single-process run** (the reference mode already exists — built in M0(b)).
  Chunked-vs-unchunked is #100-class by the engine's shape-dependent kernels
  and is documented, not gated.
- Expert-load counts reported next to tok/s, always.
- **pp go/no-go:** pp_PP ≥ 1.5 × pp_single, warm, at **n≥16 chunks (≥4k-token
  prompts at chunk 256)** — at the rev-4 bench length (≥1k ⇒ n=4) the
  overlap ceiling `2n/(n+1)`=1.6× made the 1.5× gate demand 94% pipeline
  efficiency before any real-world losses; n≥16 gives ceiling 1.88×. Pass ⇒
  chunked prefill ships (and can revive M5); fail ⇒ P2 retires.

## Milestone M7 — P3 expert parallelism

Sub-planned when M4/M6 numbers are in. Work items per architecture §12:
`MOE_FWD`/`MOE_SUM`; experts-only tail loader; `moe()` (`:2658`) partition
hook overlapping head-expert compute with the tail round-trip (the overlap
point `pipe_layer_sparse` `:3597` already uses); **partition deployment**:
`coli pp-partition` merges both hosts' `.coli_usage` into one partition file
— **taking `max_t` as a parameter and reserving head KV (~182 KB/token ×
context) before splitting expert capacity**, since §3's head budget is
context-dependent, not a constant (architecture §12); HELLO carries the
partition digest (mismatch = hard error; deterministic capacity-proportional
default without a file); PILOT piggyback prefetch;
**tail usage recording** (the EP tail never routes, so it records the expert
ids requested via `MOE_FWD` into `.coli_usage`, else its pin quality decays
across sessions — architecture §12); network-thread scheduling under the
active-spin OMP tuning (risk below).

Exit gates, split by mode:
- `PP_EXACT=1` (per-expert outputs, canonical-order merge): **byte-identical**
  to single-process — the correctness gate.
- Default mode (partial sums): documented #100-class divergence. Quantified
  gates, because "distributional parity" is otherwise unfalsifiable:
  (i) fixed-prompt greedy agreement — ≥20 diverse prompts × 64 greedy tokens
  vs single-process, agreement rate reported (primary gate; expect high but
  not 100%, #100 measured 3/5 prompts forking under a kernel-family swap);
  (ii) `coli bench` parity at **`--limit ≥400`** per task (n=40 is ±14pp per
  the README — meaningless as a gate), within the CI of that sample size.
- Measured tg on the pair vs the M4 number and vs single-host.

## Risk register

| Risk | Mitigation |
|---|---|
| P1 regression vs MTP-on baseline (cost model §3) | M3 internal-only; M4 on the critical path; tg gate with 1.15× margin before any user-visible ship |
| **P2 gate impossible as first specified** (chunking flips shape-dependent kernel families → not byte-identical to unchunked) | gate redefined against identically chunked single-process reference; chunked-vs-unchunked documented as #100-class (architecture §11) |
| **Idle sessions vs timeout; zombie connections** | in-flight-only per-request timeout + tuned keepalive; **HELLO-gated** takeover (rev-3's displace-on-accept let any bare connect destroy live state); M1 tests |
| **P2 structurally unprofitable on target hardware** (overlap ceiling 2n/(n+1) vs gate at rev-4 bench length; chunk union ≈ full expert set ⇒ ~n× re-reads of non-resident bytes — architecture §11) | M0(b) measures the penalty with zero network code; explicit cost-comparison gate; n≥16 bench spec; M0 keep/drop decision incl. the §3 EP-prefill comparison |
| **Residency→hit projection is a one-datapoint extrapolation** (27%→83% projected to 55%→93–97%; at 88% the P1.5 estimate sits on the 1.15× ship gate) | M0(a): `ROUTE_TRACE` + offline pin/LRU simulator predicts hit at target capacities before any transport code |
| P2 gate signal history (rev-2 session hit rate: decode-skewed; rev-3 byte ratio: unreachable; rev-4 heat mass: measures the wrong quantity for chunk-union misses) | rev-5 explicit cost comparison (§11) |
| GREEDY purity is a code accident (`pick_tok` `:4102`) | normative flag contract + assert/comment at call sites (M4) |
| P3 tail usage starvation (tail never routes) | tail records MOE_FWD-requested ids (M7) |
| `step_decode_batch` inexpressible in FWD | not wired; explicit error under PP (M3) |
| DSA cross-boundary selection (confirmed, `:2426-2484`) | split constrained to FULL layers + HELLO check; small-`index_topk` + mixed-map oracle; SHARED-split negative test |
| Silent checkpoint/build mismatch | three-part HELLO identity incl. sampled payload digest; negative-tested in M3 |
| P3 not byte-exact by construction (#100) | mode-split acceptance; `PP_EXACT=1`; quantified default-mode gates (M7) |
| P3 partition mismatch between hosts | single partition file + HELLO digest; deterministic default (M7) |
| **OMP tuning may delay the network thread** (`GOMP_SPINCOUNT=200000` is spin-then-yield per `:5737`, so outright starvation is unlikely — but the EP cost model's ~100 µs RTT on heterogeneous X925/A725 cores is unmeasured) | measure RTT under load in M7; reserve a core for the socket thread or relax spin only if the measurement says so |
| Chunked prefill loses to batch-union I/O at partial residency | chunk 256 + residency gate + load-count reporting (M6) |
| Cold prefill vs flat timeout | PROGRESS heartbeat; in-flight timeout counts from last frame |
| All-layer loops with NULL KV rows | M2 audit list; loopback runs with DSA on, Metal/CUDA off/on where available |
| OMP re-exec (`:5734`) dropping PP env | env survives `execv`; loopback test goes through the re-exec path |
| Windows transport assumed for free | corrected: POSIX-only P1; Winsock layer explicit backlog |
| Upstream drift | one milestone per PR against `dev`, rebase-friendly |
