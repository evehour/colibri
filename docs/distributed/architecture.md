# Architecture — two-host PP (P1), MTP-over-PP (P1.5), microbatching (P2), expert parallelism (P3)

Written against `main @ 72d3d37`; line references are to that commit.
Revision 5 changes: P2 reframed as **presumed-unprofitable-until-measured** —
rev 4 fixed the gate but not the physics: the overlap ceiling `2n/(n+1)`
contradicted the 1.5× gate at the rev-4 bench length, and the chunk-union
arithmetic (§11) says each chunk touches ~all experts per layer, multiplying
non-resident I/O by the chunk count; the gate is now an explicit cost
comparison and the bench length is chunk-count-specified (§11). §3 gains the
missing **P3 prefill term** (EP plausibly subsumes P2 — decision gate in
plan.md M0), a P1-decomposition caveat, and a gate-margin sensitivity note.
**PP/EP mode exclusivity** and P3 head-KV context scaling documented (§12).
Tail stop/EOS note (§5).
Revision 4 changes: P2 gate signal changed again — the rev-3 byte-ratio
threshold (0.8) was unreachable at the target hardware's ~55% capacity
(self-contradiction with §3); now **heat-mass-weighted residency** +
`PP_CHUNK_FORCE` override (§11). Takeover is now **HELLO-gated** — rev 3
destroyed live state on bare accept (§5, §10); `COLI_PP_TOKEN` shared secret
added. GREEDY flag contract made normative (§5, verified against
`pick_tok` `:4102`); weight-digest scope under pruned copies (§5); keepalive
parameters, per-req_id timer, PROGRESS interval pinned down (§5); P3 tail
usage recording (§12).
Revision 3 changes: P2 exactness vs *identically chunked* single-process run
(§11); idle/in-flight timeout split (§4/§5); DRAFT frame + greedy piggyback
(§5); sampled-payload weight digest (§5); `step_decode_batch` unreachable
under PP (§5); P3 partition deployment (§12); cost-model asymmetry note (§3).

## 1. Where the engine splits

Every forward path follows one pattern (`step()` `c/glm.c:3835`, `step_all()`
`:3850`, `step_decode_batch()` `:3865`):

```
embed_row(token → x)                     x: [S × D] f32, D = hidden (6144)
layers_forward_rows(x, layers 0..n-1)    single mutable hidden state
rmsnorm(final_norm) → matmul(lm_head)    → logits [n_pos × vocab]
```

The only state crossing a layer boundary is `x` — **24 KB per token**. The KV
cache is per-layer (`Lc[i]`/`Rc[i]`/`Ic[i]`, `kv_alloc` `:3786`), so layer
ownership cleanly partitions KV. The layer loop (`layers_forward_rows`
`:3714`) is the cut point.

GLM-5.2 layer inventory: 78 main layers (0–2 dense, 3–77 sparse) + MTP head at
index 78. The default split balances **sparse-layer count** (`split≈40`),
subject to the DSA placement constraint in §6.

## 2. Roles

```
┌─ HEAD (driver) ────────────────┐   TCP    ┌─ TAIL (worker) ────────────────┐
│ CLI / chat / serve gateway     │  ──────▶ │ accept loop (takeover, §10)     │
│ tokenizer, sampling, grammar   │  FWD     │ layers [split..77]              │
│ embed table                    │          │ final_norm, lm_head             │
│ layers [0..split)              │  ◀──────│ embed replica + MTP head (P1.5) │
│ KV for its layers              │  LOGITS  │ KV for its layers               │
│ expert cache/pin for its layers│          │ expert cache/pin for its layers │
└────────────────────────────────┘          └────────────────────────────────┘
```

Head is the unchanged user-facing engine. Tail is a layer server: it loads
only its layer range and, for each FWD frame, runs its layers plus the output
head, returning logits. It is indexed purely by the `pos_base` the head sends.
From P1.5 the tail additionally runs the MTP draft loop (§5, §7).

## 3. Cost model

All estimates in these docs come from this section; #136 is the only GB10
datapoint and provides the baseline decomposition. Normalizing one warm
decoded token to 1.0 on a single Spark (MTP on):

```
baseline 1.0 ≈ 0.69 matmul + 0.31 disk           (#136: 130 s vs 58 s)
matmul 0.69 ≈ 0.21 attention+shared+router+head + 0.48 routed experts
              (routed ≈ 70% of matmul: 75 layers × 8 experts × gate/up/down
               dominates the resident attention set)
```

**Residency arithmetic (the term everything hinges on).** Per host:
121 GB unified − dense resident (~10 GB) − KV + runtime + OS (~10–15 GB)
≈ **~95–100 GB usable for experts**, against an owned half of ~185 GB →
**~55% capacity residency**. #136 reached 83% *decode* hit rate at only ~27%
capacity thanks to routing-heat skew and the learned pin; at ~55% capacity the
projected decode hit rate is ~93–97%, shrinking the disk term from 0.31 to
roughly 0.05–0.12. Note the skew argument applies to *decode*; broad prefill
routing tracks raw residency much more closely — which is why §11 gates
chunking on residency, not on session hit rate. This projection is the
load-bearing assumption of all gains and the first thing to measure.

**P1 (per token, MTP off on both sides of the comparison):**
`t ≈ 0.69 matmul (serial across hosts, unchanged) + 0.05–0.12 disk + ~0.001 wire`
→ **1.23–1.35×** vs an MTP-off single host. Caveat: the 0.69/0.31
decomposition was measured MTP-on; MTP-off decode is all S=1 forwards without
verify-batch amortization, so the ratios shift somewhat — acceptable for an
internal-only estimate, flagged here so nobody quotes it externally. The real
baseline (#136) has MTP on; forcing MTP off costs more than PP gains, so
**P1 alone is expected to measure below 0.50 tok/s**. Hence P1.5 and the
go/no-go gate in plan.md.

**P1.5 (MTP over PP):** restores the speculation lever on top of P1's disk
term → **~1.2–1.4× vs the real #136 baseline**. On the greedy path the draft
exchange piggybacks on LOGITS (§5) and adds no round trip; under sampling the
DRAFT round trip is one small frame per emitted token — noise.
**Margin sensitivity:** the ship gate is 1.15× (plan.md M4); if measured hit
lands at ~88% instead of the projected 93–97% (disk′≈0.18), the estimate
drops to ~1.15× — borderline. This is why plan.md M0 validates the residency
projection *before* any transport code is written.

**P2 (prefill):** pipeline overlap bounded by fill/drain: with two equal
stages and n chunks, the ceiling is **2n/(n+1)** (n=4 → 1.6×, n=16 → 1.88×).
Economics, the chunk-union re-read arithmetic, and gating in §11 — P2 is
presumed unprofitable on the target hardware until M0(b) measures otherwise.

**P3 prefill (the term rev ≤4 omitted, and the reason P2 may not deserve to
exist):** EP prefill keeps the **whole-prompt batch-union** — one forward, no
chunking, no re-read penalty, no fill/drain ceiling — while parallelizing the
dominant routed-expert GEMMs across both hosts (~2× on that term) and
splitting expert-miss I/O across two NVMe drives. Wire cost for a 1k-token
prompt: 75 layers × 2 × S×24 KB ≈ 3.6 GB ≈ ~0.3 s at 200 GbE — small against
a multi-minute cold prefill and modest against a warm one. Projected pp gain
**~1.6–1.9×, the same class P2 promises, without P2's two structural
penalties**. Consequence: a decision gate in plan.md M0 compares this
projection (on measured M0 data) against P2's — if EP prefill matches or
beats it, M6 is dropped entirely.

**P3 (per token):**
`t ≈ 0.21 attention (head, serial; tail idle → §12 prefetch piggyback)
   + max(head_experts, tail_experts) routed (parallel)
   + disk′ + ~0.01 wire+sync (75 RTT × ~100 µs)`
The two parallel shares are *not* exactly 0.24/0.24: the capacity-aware
partition (§12) trades compute balance against miss cost, and head capacity
(~95 GB after dense+KV) is smaller than tail's (~110 GB, expert-only), so the
optimum gives the tail slightly more compute. The residual imbalance is small
(shares within a few points of 0.24) and is absorbed into the ranges below.
With disk′ unchanged at 0.31: `t≈0.76` → **1.3× floor** (the honest Amdahl
ceiling of matmul redistribution alone). With the residency projection holding
(disk′≈0.06): `t≈0.51–0.56` → **~1.8–1.9×**. The headline number *requires*
the disk collapse; quote both. The ~100 µs RTT assumption further requires the
tail's network thread to actually get a core under the engine's active-spin
OMP tuning (`:5734`) — see the plan.md risk register.

## 4. Configuration surface

Env-only in P1 (CLI flags land with the `coli` milestone). All default off —
an unset environment builds and runs exactly as today. POSIX-only in P1
(deployment target is Linux/aarch64; Windows transport is backlog — `compat.h`
has **no** socket shims).

| Var | Host | Meaning |
|---|---|---|
| `COLI_PP_LISTEN=<port>` | tail | run as layer server |
| `COLI_PP_PEER=<host:port>` | head | forward tail layers here |
| `COLI_PP_SPLIT=<n>` | both | first tail layer (default: sparse-balanced, adjusted per §6; HELLO-verified) |
| `COLI_PP_BIND=<addr>` | tail | listen address (default `127.0.0.1`; set to the direct-link IP in deployment) |
| `COLI_PP_TIMEOUT=<s>` | both | **in-flight** timeout (default 300): runs per outstanding request, keyed to the **oldest incomplete `req_id`** (so with two chunks in flight, PROGRESS for chunk *k* cannot mask a stalled *k+1*). Idle sessions never time out (§5) |
| `COLI_PP_TOKEN=<secret>` | both | shared secret carried in HELLO; mismatch refuses the handshake. Closes the whole port-scanner/wrong-head class on an otherwise unauthenticated port for a few lines of code |

## 5. Wire protocol

Plain TCP, one persistent connection, binary little-endian, length-prefixed
frames, `TCP_NODELAY`. The application never times out an idle session — a
user stepping away between turns generates no frames, and that is healthy.
Keepalive is configured explicitly (`TCP_KEEPIDLE=30, TCP_KEEPINTVL=10,
TCP_KEEPCNT=3` — the Linux defaults start after two idle *hours*, which would
make bare `SO_KEEPALIVE` decorative), but it is a secondary mechanism: the
primary zombie resolution is HELLO-gated takeover (below).

```
frame := magic u32 ("CPP1") | type u8 | flags u8 | rsvd u16 | req_id u32 | len u64 | payload[len]
```

| Type | Dir | Payload |
|---|---|---|
| `HELLO` | head→tail | protocol version + **three-part identity** (below) + runtime: split, max_t, S limits, decode-policy hint (greedy/sampling, revisable per FWD) |
| `HELLO_ACK` | tail→head | tail's identity; mismatch = hard error both ends |
| `FWD` | head→tail | `S i32, pos_base i32, want u8 (LAST\|ALL), flags u8 (GREEDY), ids[S] i32 (P1.5), x[S×D] f32` |
| `LOGITS` | tail→head | `n_pos i32, logits[n_pos × vocab] f32` + P1.5 greedy piggyback: `n_draft i8, draft_ids[n_draft] i32` (§ below) |
| `PROGRESS` | tail→head | `layers_done i32` — heartbeat during long forwards (cold prefill legitimately takes minutes); once a forward exceeds ~5 s, sent at least every `COLI_PP_TIMEOUT/3` seconds (layer-count spacing chosen to satisfy that bound); resets its request's in-flight timer |
| `DRAFT` (P1.5, sampling only) | head→tail / tail→head | request: `accepted_id i32, accepted_pos i32`; reply: `n i8, draft_ids[n] i32` |
| `ERROR` | tail→head | code + message; head aborts the turn |
| `BYE` | either | clean shutdown |

**HELLO identity (all three required):**
1. *Architecture digest*: n_layers, hidden, vocab, kv_lora, qk_rope,
   first_k_dense, has_dsa + full/shared indexer map, quant container bits.
2. *Weight identity*: digest over the safetensors index (per-tensor name,
   shape, dtype, byte-length, per-file size) **plus a sampled payload
   digest** — per tensor, a few KB hashed at deterministic offsets seeded by
   the tensor name. The index part alone catches size-changing variants
   (int4- vs int8-MTP heads, #8); the sampled part catches same-shape,
   same-size, different-bytes checkpoints (e.g. two re-conversions from
   different converter versions) at a cost of seconds, not a 370 GB hash.
   **Scope:** the index digest is the *mutual* hard gate (the index files
   exist on both hosts even under the pruned-copy backlog optimization); the
   payload digest covers each host's **loaded tensor set** — with full copies
   that is effectively mutual verification, with pruned copies it degrades to
   per-host self-attestation over disjoint sets, and that reduced coverage is
   part of what the pruned mode documents.
   Additionally HELLO carries `COLI_PP_TOKEN` when set (§4).
3. *Build/kernel fingerprint*: engine version, target arch/kernel family
   (AVX2 / AVX-512 / VNNI / i8mm / scalar), numerics-relevant env (`IDOT`,
   `I4S`, `I4_ACC512`, CUDA/Metal enablement). Mixed kernel families fork
   greedy output by the #100 mechanism; mismatch is an error unless
   `COLI_PP_ALLOW_KERNEL_MISMATCH=1`.

**MTP over the wire (P1.5).** `ids[S]` in FWD lets the tail run `mtp_absorb`
(`:3841`) for positions whose next token is known, i.e. all but the last;
**the absorb for the last accepted position is deferred by definition** until
its next-id arrives (in the next FWD's `ids`, or in a DRAFT request) — this
deferral is normative tail behavior, not an implementation detail. Two paths:

- *Greedy (also the benchmark path):* acceptance is a pure function of the
  logits the tail already holds — verified: `pick_tok` (`:4102`) is bare
  `argmax_v` when `g_temp<=0`, `ban` only reaches the sampling branch, and
  grammar supplies drafts without constraining acceptance. The tail computes
  the argmax chain itself, runs the draft loop (MTP head, embed replica,
  lm_head — all tail-side), and **piggybacks the next drafts on the LOGITS
  reply**. No DRAFT round trip exists on this path.
  The tail has no stop/EOS concept: its argmax chain may draft past a stop
  token the head will end the turn on. Harmless by construction — the drafts
  are simply discarded, and the deferred-absorb rule means no unconfirmed
  next-id ever reaches the MTP KV — noted so an implementer doesn't "fix" it.
  **Normative contract, because today's purity is a code accident:**
  `GREEDY=1` is the head's *guarantee* that it applies no post-logits token
  filtering whatsoever; any future head-side feature that filters greedy
  tokens (ban lists, hard constrained decoding) MUST clear the flag and fall
  back to the DRAFT path, else the tail's argmax chain silently diverges from
  the head's stream and speculative absorbs poison the MTP KV with wrong
  embeds. The `pick_tok` call sites carry this contract as an
  assert/comment (plan.md M4).
- *Sampling:* the head samples, then sends DRAFT
  `{accepted_id, accepted_pos}`; the tail performs the deferred absorb for
  `accepted_pos` and replies with fresh draft ids. Verification in both paths
  is the existing `want=ALL` batch — the engine's rejection-sampling contract
  is unchanged.

Other protocol law:

- **`pos_base` is the single source of KV truth.** The tail writes KV rows at
  `pos_base..pos_base+S-1` exactly as the single-process engine does; prefix
  reuse/re-prompts (`:5086`) ride the same causal-overwrite invariant. No
  trim/rollback frames.
- **FWD expresses contiguous-KV forwards only.** The ragged path
  (`step_decode_batch` `:3865`, per-row KV slots and positions) is
  *unreachable* under PP because `KV_SLOTS>1` is rejected at startup; the PP
  build returns an explicit error if it is ever reached rather than wiring an
  inexpressible call (see plan.md M3).
- **Session replacement (takeover, HELLO-gated):** a new connection displaces
  the current session **only after its HELLO passes the full three-part
  identity check (+ token)**; until that moment the existing session is
  untouched and the newcomer gets no state access. A bare TCP connect (port
  scanner, monitoring probe, stray second head) is harmless, and a newcomer
  whose HELLO is *rejected* costs nothing — rev 3's displace-on-accept lost
  the live session in both cases. Zombie resolution is preserved: a restarted
  head presents a valid HELLO and wins; the dead socket is closed at that
  point. (This also makes the M1 takeover test loopback-realistic: kill on
  loopback produces FIN/RST, never a true half-open socket, so the testable
  property is exactly "valid HELLO displaces / invalid HELLO changes
  nothing".)
- f32 crosses the wire as raw bytes (no re-quantization): P1/P1.5 output must
  be **byte-identical** to single-process greedy. P2's criterion is defined
  against a chunked reference (§11); P3's is mode-split (§12).
- Full-length send/recv loops (partial I/O is normal at these frame sizes).

Per decode token the wire carries 24 KB + ids head→tail and ~0.6 MB of logits
back; <1 ms at 200 GbE against a ~2 s token.

## 6. DSA constraint on split placement

**Confirmed cross-layer dependency** (`c/glm.c:2419-2484`): only FULL indexer
layers (`idx_type==1`) compute the top-`index_topk` selection; it is stored in
the model-global `m->dsa_sel/m->dsa_nsel` and **reused by every subsequent
SHARED layer** (`:2484`). If the first tail layer were SHARED, the selection
it needs would exist only on the head: the tail would silently reuse a stale
selection from its own previous forward, or fall back to dense — breaking
byte-exactness either way, and only once context exceeds `index_topk` (2048),
far beyond any short smoke test.

Rule: **`idx_type[split] == 1` (or DSA absent) is a startup requirement,
verified in HELLO.** The indexer map is periodic (`:1288`), so a FULL layer
exists near any desired split; startup suggests the nearest valid one.
Shipping the selection inside FWD (~8 KB/position) would lift the constraint
and is backlog. Test implications — including why `DSA_FORCE=1` alone cannot
catch this bug class, and why the tiny oracle must contain SHARED layers for
the negative test to mean anything — are in plan.md M3 and workflow §1.

## 7. Feature interaction matrix

| Feature | P1 | P1.5 | Why |
|---|---|---|---|
| DSA sparse attention | works, split-constrained (§6) | same | selection dependency crosses SHARED runs, never a FULL boundary |
| CUDA / Metal tier | works, per host | same | device placement orthogonal to layer ownership |
| PILOT / LOOKA | works, per host | same | cross-boundary prediction lost for 1 of 75 layers — accepted for PP (revisited for EP, §12) |
| expert cache, PIN, REPIN, `.coli_usage` | works, per host | same | per-layer state |
| MTP speculation | **forced off, warn** | **works** — tail-side draft loop, greedy piggyback / sampling DRAFT per §5 | P1-only MTP-off is a measured regression risk (§3) — P1.5 is on the critical path |
| KVSAVE / warm reopen | forced off, warn | same | needs two-half persistence + consistency handshake; backlog |
| multi-slot serve (`KV_SLOTS>1`) | rejected at startup | same | FWD cannot express the ragged path (§5); backlog |
| grammar drafts, sampling, `:more` | work unchanged | grammar-forced spans join the same verify batch | head-side |
| TF oracle | works | works | the acceptance harness |

## 8. Memory & loading

- Loader: `model_init` (`:1425`) skips foreign layers. Head also loads
  `embed`; tail loads `final_norm` + `lm_head` (+ embed replica ~1 GB int8
  and MTP row `:1470` from P1.5). Resident-bytes accounting (`:1547`)
  follows.
- KV: `kv_alloc` (`:3786`) allocates only owned layers; all-layer loops
  (KV save/load `:4629`ff, CUDA shadow, Metal register) gain NULL guards.
- Shard files containing only foreign layers may be absent from a host's disk
  (tensors resolve by name on demand, `c/st.h`); full copies are the P1
  default.
- Expert cache / pin / usage: untouched — foreign layers never route; each
  host's RAM auto-budget sees only its own resident set.

## 9. Failure model

- Socket error, or in-flight timeout (no frame for `COLI_PP_TIMEOUT` while a
  request is outstanding): head aborts the turn via the soft-stop path
  (`:4129`), session marked broken; reconnect = new HELLO ⇒ tail wiped (§10),
  head re-prefills. KV replay is backlog.
- Idle sessions are healthy indefinitely; dead peers are detected by TCP
  keepalive, and a restarted head simply takes over (§5).
- Tail validates every FWD against HELLO bounds (`S`, `pos_base` vs `max_t`)
  and answers `ERROR` rather than trusting the peer.

## 10. Reconnect semantics (normative)

1. A new connection's HELLO **passes the full identity check (+ token)** ⇒
   the tail closes any existing session's socket and invalidates all sequence
   state (KV, MTP window, DSA selection) before sending HELLO_ACK — whether
   or not the old peer was alive.
2. Until that point, an incoming connection has no effect on the existing
   session; a rejected HELLO closes only the newcomer.
3. Head treats any established session as void after any socket error; it
   must re-HELLO and re-prefill.
4. `.coli_usage` and pinned experts survive reconnects (not sequence state).

## 11. P2 — chunked prefill microbatching (conditional — presumed unprofitable until M0(b) measures otherwise)

Head forwards chunk *k+1* through its layers while the tail processes chunk
*k*; causality holds because each host's KV for chunk *k* completes before its
own *k+1* work. `want=LAST` on the final chunk only. Two FWD frames in flight
⇒ async send + reply queue in the transport.

**Why P2 is presumed unprofitable on the target hardware (the honest
arithmetic revs 2–4 avoided):**

1. *Overlap ceiling vs gate:* two equal stages, n chunks → ceiling
   `2n/(n+1)`. A ≥1k-token prompt at `PP_CHUNK=256` is n=4 → ceiling 1.6×,
   so the 1.5× ship gate would demand 94% pipeline efficiency with I/O
   penalty, stage imbalance, and wire all at zero. The roadmap's 1.7–1.9×
   needs n≥8–16. Therefore the **pp benchmark and gate are specified at
   n≥16 (prompts ≥4k tokens at chunk 256)**, ceiling 1.88×.
2. *Chunk-union re-reads:* per layer, a 256-token chunk routes
   `1−(1−8/256)^256 ≈ 1−e⁻⁸ ≈ 99.97%` of all 256 experts — a chunk's union
   is effectively the full expert set. Each chunk therefore misses ≈ the
   layer's **non-resident bytes** (~45% at §3's capacity), and n chunks
   re-read them ~n times where the unchunked batch-union baseline reads them
   **once**. §3's own admission that broad prefill routing tracks *raw*
   residency (not heat) applies squarely here.

**Gate (explicit cost comparison — the rev-4 heat threshold measured the
wrong thing, since heat coverage does not predict chunk-union misses):**
chunking engages only when `S ≥ 16×PP_CHUNK` **and** the estimated overlap
saving exceeds the estimated re-read cost, both computed at prefill start
from quantities the engine already has: saving ≈ `(1 − (n+1)/2n) ×
est_prefill_time`; re-read cost ≈ `(n−1) × Σ_layers(non-resident expert
bytes) / measured_read_bw`. Rates come from the session's own measured disk
bandwidth and matmul throughput (the stats line already tracks both).
`PP_CHUNK_FORCE=1` bypasses the gate for A/Bs; `PP_CHUNK` default stays 256.
M0(b) (plan.md) measures the re-read penalty on a single host with zero
network code — if it, or the §3 EP-prefill comparison, comes out against P2,
**M6 is dropped and this section becomes an archived design note**.

**Exactness (P2 is *not* byte-identical to unchunked — by the engine's own
documented numerics).** Kernel families are selected per shape (README:
"routing decided per shape by measurement — int4 single-row stays f32"; #100:
batched S>1 rounds differently from single-token). Under batch-union MoE an
expert's row count is the number of positions routed to it *in that batch*;
chunking changes those counts (an expert receiving 3 rows in a 1024-token
union may receive 1 row in a 256-token chunk → different kernel → different
rounding). Across 75 layers × 256 experts × several chunks, at least one such
boundary crossing is a near-certainty. Therefore the P2 gate compares chunked
PP against an **identically chunked single-process run** (the single-process
engine gains a test-only chunked-prefill mode, plan.md M6) — byte-identical
at that comparison, which isolates exactly the thing P2 adds: the network
split. Chunked-vs-unchunked divergence is the pre-existing #100 class and is
documented, not gated on.

(Gate-signal history, kept because each wrong signal teaches something:
rev 2's session hit rate was decode-skewed and absent on first prefill;
rev 3's byte ratio ≥0.8 could never engage at §3's ~55% capacity ceiling;
rev 4's heat-mass coverage fixed reachability but measured the wrong
quantity — chunk-union misses track *raw* non-resident bytes, not heat. The
rev-5 cost comparison above prices the actual trade.)

## 12. P3 — expert parallelism (tail as stateless expert server)

The cut moves inside `moe()` (`:2658`). Head runs all attention, shared
experts, routers, KV, and output head, plus its expert partition; tail holds
only expert weights. Per sparse layer: head sends post-attention `nrm`
(24 KB) + the routed (id, weight) pairs in the tail's partition; both compute
concurrently; tail returns its partial sum (24 KB). Reuses P1's transport,
HELLO identity, takeover/idle semantics, failure model; new frames
`MOE_FWD`/`MOE_SUM`; the tail loader becomes "experts-only" (a variant of
P1's range loader).

**PP and EP are mutually exclusive per session.** The tail's resident weight
set differs entirely (a layer range vs an expert partition, ~10² GB either
way), so "P2 for prefill, EP for decode" in one session is impossible without
reloading the tail. A session runs one topology, declared in HELLO. If EP
ships as the product default (the expected outcome if M7 lands), PP-mode
code survives as the P1 test harness and — only if M6 survived its decision
gates — as an explicitly prefill-optimized alternative mode.

**Head KV scales with context and eats the expert budget.** All 78 layers'
KV lives head-side under EP: at the engine's measured ~182 KB/token, a 4k
context costs ~0.7 GB but 128k would cost ~23 GB out of the head's ~95 GB —
§3's capacity arithmetic is **context-dependent**, so `coli pp-partition`
takes `max_t` as a parameter, reserves head KV first, and shifts
correspondingly more (and colder) experts to the tail for long-context
sessions. It is not a constant.

**Exactness (mode-split — the P1 criterion cannot apply).** Adding
head-partial + tail-partial changes f32 accumulation order vs the
single-process expert-rank loop, and int4 GLM-5.2 sits close enough to argmax
ties that one rounding change can flip a token (#100). Default mode ships as
a documented member of the #100 divergence class. For verification,
`PP_EXACT=1` makes the tail return **per-expert outputs** (8 × 24 KB ≈
190 KB/layer, ~14 MB/token — fine on the direct link) which the head merges
in canonical expert-rank order — byte-exact, slower; the M7 correctness gate
runs in this mode. Quantified default-mode gates are in plan.md M7.

**Partition: objective and deployment.** Objective: `minimize
max_host(compute_host + miss_rate_host × miss_cost)` under per-host capacity
— *not* equal heat; the head carries dense + KV so its expert capacity is
smaller, and equal-heat splitting starves head residency while the tail
idles. Deployment mechanism (normative): an offline tool
(`coli pp-partition`) merges the two hosts' `.coli_usage` histograms and
emits one partition file; **both hosts load the same file, and HELLO carries
its digest** — mismatch is a hard error, exactly like the split check. The
partition is static per session; there is no live-repartition frame. Without
a partition file, a capacity-proportional default (cold experts to the tail)
applies and its derivation is deterministic from HELLO-checked inputs, so the
digest check still holds.

**PILOT piggyback.** In PP, cross-boundary prefetch loss was 1/75 layers; in
EP every layer's tail miss sits on the synchronous critical path. The engine
already measures next-layer routing as 71.6% predictable (`PILOT`).
`MOE_FWD` therefore carries the predicted next-layer expert ids for the
tail's partition, letting the tail issue its next-layer reads while computing
the current layer.

**Tail usage recording.** The EP tail never routes, so the engine's
routing-time usage recording never fires there: left alone, the tail's
`.coli_usage` would stop growing, its next-session pin quality would decay,
and the workflow smoke gate ("usage grows on both hosts") would be false by
design. Normative: the tail records every expert id requested via `MOE_FWD`
into its usage history, exactly as if it had routed them.
