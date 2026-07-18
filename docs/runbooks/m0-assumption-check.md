# M0 runbook — measure the two load-bearing assumptions (single host, zero network code)

Executes Milestone M0 of [../distributed/plan.md](../distributed/plan.md).
Design context: [../distributed/architecture.md](../distributed/architecture.md)
§3 (cost model, the residency→hit projection) and §11 (chunk-union re-read
arithmetic). Written against `main @ 72d3d37`.

**Hardware: exactly one host.** M0 deliberately needs no second machine, no
`pp.h`, no network — its purpose is to measure, on the existing single-host
engine, the two assumptions every distributed gain estimate rests on, *before*
any transport code exists. Two Sparks first become necessary at M3/M4
(cross-host correctness smoke + the tg go/no-go) and deployment.

The runbook has four parts: **A** build the three small measurement tools
(they do not exist yet — they are M0's implementation deliverables), **B** run
the measurements, **C** decide from the numbers, **D** record and update docs.

---

## Part 0 — prerequisites

- One DGX Spark (GB10, ~121 GB unified) — or, degraded but still useful, any
  Linux host whose RAM:model ratio is broadly similar; note the #136 machine
  is the calibration anchor, so a Spark is strongly preferred.
- The converted **GLM-5.2 int4** model (~370 GB) on local NVMe (README
  "Download the model"; `ls -l <model>/out-mtp-*` must show the **int8** MTP
  sizes `3527131672 / 5366238584 / 1065950496`).
- Engine built natively: `cd c && make glm ARCH=native` (aarch64 → i8mm
  kernels; banner should confirm).
- A **matured `.coli_usage`** next to the model (several sessions or a
  `warmup`-style loop first — README "Warmup"): M0(a)'s pin simulation and
  M0(b)'s warm runs are meaningless against an empty usage history.
- Python 3 for the simulator; ~1 GB free for traces.
- Record before starting: commit hash, `nproc`, RAM, SSD model,
  `iobench` numbers (README "How to test it" step 1) — these go in the
  result issue.

## Part A — the three measurement tools (small, single-host, upstreamable)

Implement in this order; each is independently testable. None may change
behavior when its env var is unset.

### A1. `ROUTE_TRACE=<file>` — routing trace recorder (`c/glm.c`)

- Hook point: `moe()` (`c/glm.c:2658`), immediately after the top-k routing
  choice is final for each position — the same information the existing
  `STATS`/`.coli_usage` recording sees, but **preserving order**, which
  frequencies lose and LRU simulation needs.
- Binary append format (little-endian):
  - file header once: magic `CTR1`, `n_layers u16, n_experts u16, topk u8`;
  - per record: `pos u32, layer u16, S u8, ids[S×topk] u16` (decode records
    have S=1; prefill records carry the batch so the simulator can apply
    batch-union semantics).
- Buffered writes, flushed at turn end; no impact when unset (guard the whole
  path on a `g_route_trace` FILE* being non-NULL).
- Sanity test: a 4-token run on the tiny oracle produces
  `4 × n_sparse_layers` records with ids < n_experts.

### A2. `tools/sim_expert_cache.py` — offline pin+LRU replay

- Input: one or more A1 traces, expert byte-size (from config: int4 expert
  ≈ 19 MB — read it from the model dir, don't hardcode), and either a
  `.coli_usage` file for the pin or `--pin-from-trace` (heat from the first
  N% of the trace).
- Model: per-layer pin of the hottest experts filling `--pin-gb`, plus a
  per-layer LRU with `--cache-slots` (mirror the engine's per-layer-cap
  semantics), replayed over the trace in order; batch records count each
  unique expert once (batch-union).
- Output: overall and per-layer hit rate, misses/token, at each requested
  capacity point.
- **Calibration is mandatory before extrapolation** (Part B).

### A3. `PREFILL_CHUNK=<n>` — single-process chunked-prefill test mode (`c/glm.c`)

- Where prefill currently issues one `layers_forward(x, S, 0)` over the whole
  prompt (e.g. the `:4257`/`:4326` call sites), `PREFILL_CHUNK=n` splits S
  into ⌈S/n⌉ sequential chunks, each a full pass over all layers with the
  correct `pos_base`. No pipelining, no network — this exists to measure the
  chunk-union re-read penalty and, later (M6, if P2 survives), to serve as
  the byte-exact chunked reference.
- Must print per-prefill: chunk count, total expert loads (count + bytes),
  prefill wall time — extend the existing stats line or a `[chunk]` stderr
  line.
- Unset ⇒ bit-identical behavior to today (guard everything).

## Part B — measurements

### B1. Calibration (do this first; it validates the simulator, not the design)

1. Run a normal session (`--ngen 64`, 4+ diverse prompts) with
   `ROUTE_TRACE=cal.bin` **and** note the engine's own reported expert hit
   rate from the per-turn stats line.
2. Replay: `python tools/sim_expert_cache.py cal.bin --pin-gb <actual pin>
   --cache-slots <actual cap>` (read both from the session's startup log).
3. **Gate: simulated hit within ±5 pp of the engine's reported hit.** If not,
   the simulator's model is wrong — fix it before any extrapolation; every
   downstream number depends on this step.

### B2. M0(a) — residency→hit at target capacities

1. Collect ≥8 diverse prompts × 64–128 decode tokens of trace (mix code,
   prose, multilingual — routing breadth matters; reuse the `warmup.ps1`
   prompt set idea).
2. Replay at:
   - `--capacity-gb ~55%-of-owned` → the PP per-host point (§3: ~95–100 GB
     usable / ~185 GB owned);
   - the EP points: head ≈ usable−KV(max_t), tail ≈ full usable (see
     architecture §12 head-KV note);
   - 2–3 points around each (±10 GB) to see the slope, not just one value.
3. Record: predicted hit per point, per-layer outliers (a few pathologically
   cold layers can dominate misses).

### B3. M0(b) — chunk re-read penalty

1. Two prompts ≥4k tokens (n=16 at chunk 256) — real text, not repeated
   filler (filler collapses routing diversity and flatters chunking).
2. Matrix: {unchunked, `PREFILL_CHUNK=1024` (n=4), `PREFILL_CHUNK=256`
   (n=16)} × {cold, warm} × 3 runs, medians.
   - cold = page cache dropped (`echo 3 > /proc/sys/vm/drop_caches`) with
     `.coli_usage`/pin intact — that is the realistic "first long prompt of a
     session" state;
   - warm = immediately repeated run.
3. Record per cell: prefill time, expert loads (count and bytes), the A3
   `[chunk]` line. §11 predicts loads scaling ≈ n× on the non-resident
   fraction; the measurement is exactly that curve.

## Part C — decision procedure

### C1. Roadmap branch (from B2, the §3 projection check)

| Predicted hit @ PP point | Action |
|---|---|
| **≥93%** | §3 stands. Proceed M1 → M2 → M3 → M4 as planned. |
| **88–93%** | P1.5's estimate sits on the 1.15× ship gate (§3 margin note). Decide *now*, before M2's engine surgery, whether the PP decode path is worth building: if the slope from B2's nearby capacity points is shallow (hit barely improves with more GB), prefer EP-first. |
| **<88%** | Rescope **EP-first**: M1 (transport) → M7, skip M2–M6 PP surgery. Rationale: PP's entire gain is the disk term; EP keeps a residency-independent 1.3× matmul-redistribution floor (§3). |

### C2. P2 keep/drop (from B3 + the §3 EP-prefill projection)

Drop M6 (P2) if **either**:
- B3 confirms ~n× re-read scaling and the measured chunked prefill best case
  (even before adding network overhead) beats unchunked by less than the
  overlap ceiling would need — i.e. the re-read cost visibly eats the
  theoretical 1.88× (n=16) margin; **or**
- the EP prefill projection, re-priced with B2/B3's measured disk and matmul
  rates, matches or exceeds P2's measured best case.

Keep M6 only if chunking measurably wins on this hardware. Either way the
decision is recorded with numbers, not vibes.

### C3. Sanity cross-check

Recompute §3's decode model with measured inputs (hit → disk′) and check the
P1.5 and EP tg ranges still hold; if the recomputed P1.5 estimate falls below
1.15×, C1's middle row applies regardless of the raw hit number.

## Part D — recording and doc updates

1. **Issue** (project convention): commit, hardware, iobench numbers, exact
   commands, all medians, the C1/C2 decisions. This is the distributed
   effort's first real datapoint — write it so #136's author could reproduce
   it.
2. **Design-doc updates forced by the outcome:**
   - `distributed/architecture.md` §3: replace the projected hit/disk′ with
     measured values; strike the "first thing to measure" caveat.
   - `distributed/README.md` roadmap: mark the chosen branch (full / EP-first)
     and P2's fate; adjust the estimate column to measured-based numbers.
   - `distributed/plan.md`: M0 marked done with a link to the issue; M6
     kept/dropped; if EP-first, mark M2–M6 accordingly.
   - This runbook: append a "Result" section with the issue link.
3. **Optional upstream PRs** (each stands alone, per `CONTRIBUTING.md`, to
   `dev`): A1 `ROUTE_TRACE`, A2 simulator, A3 `PREFILL_CHUNK`. Upstreaming
   A1/A2 lets other users' hardware produce traces — more datapoints for the
   residency model than one Spark can provide.
