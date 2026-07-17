# Distributed inference (two-host pipeline / expert parallelism)

Design docs for running one colibrì model across **two networked hosts** (the
motivating hardware: 2× DGX Spark / GB10, 121 GB unified memory each, connected
back-to-back over their ConnectX 200 GbE ports).

Status: **design phase, revision 5; M0 measurement tooling implemented**
(`ROUTE_TRACE` pre-existed; `c/tools/sim_expert_cache.py` and the
`PREFILL_CHUNK` chunked-prefill test mode landed — the M0 *measurements* and
the P2 keep/drop decision are still pending). No transport or engine-split
code exists. Written against `main @ 72d3d37`. Revisions 2–5 incorporate
four rounds of external design review; the material changes are listed in
each doc's header.

| Doc | Contents |
|---|---|
| [architecture.md](architecture.md) | Split point, wire protocol, cost model, memory/KV layout, feature matrix, failure model |
| [plan.md](plan.md) | Phased implementation plan, go/no-go gates, acceptance criteria, risks |
| [workflow.md](workflow.md) | Dev loop (single-machine loopback), validation harness, two-Spark deployment, benchmark protocol |

## Why

A single 121 GB host cannot hold the ~370 GB int4 expert set; the measured
single-Spark profile ([#136](https://github.com/JustVugg/colibri/issues/136))
is 0.50 tok/s warm, **matmul-bound** (matmul 130 s vs disk 58 s, hit 83%),
**with MTP speculation active** (73% acceptance, 3.20 tok/forward). Two hosts
give ~2× the expert residency and, in the EP phase, two CPUs computing expert
matmuls in parallel.

## Roadmap

Each phase ends token-exact-validated (the P3 criterion is redefined — see
architecture §9) and `make check` green before the next begins.

| Phase | What | Single-request estimate (cost model: architecture §3) |
|---|---|---|
| **P0 — zero-network assumption check** (plan.md M0) | On one existing host, half a day: (a) `ROUTE_TRACE` + offline pin/LRU simulator validates the residency→hit projection *every* gain estimate rests on; (b) single-host chunked-prefill A/B measures P2's re-read penalty. Ends with the **P2 keep/drop decision** (incl. the EP-prefill comparison, §3). | n/a — this phase buys information, not speed |
| **P1 — pipeline parallel (PP=2)** | Head runs embed + layers `[0,split)`; tail runs layers `[split,78)` + output head. **MTP forced off** → P1 alone is expected to land **below** the MTP-on single-host baseline. **Internal milestone only, not user-shipped.** | tg ~1.2–1.4× vs an *MTP-off* baseline; likely **<1×** vs the real #136 baseline |
| **P1.5 — MTP over PP** | Draft loop runs tail-side (MTP head + final hidden already live there; embed replicated, ~1 GB int8); greedy path piggybacks drafts on LOGITS with no extra round trip. **tg go/no-go gate here: ships only at ≥1.15× the single-host MTP-on baseline** (plan.md M4). | tg ~1.2–1.4× vs the real MTP-on baseline |
| **P2 — chunked prefill microbatching** (**conditional** — presumed unprofitable until P0 measures otherwise) | Prompt chunks pipelined across hosts. Two structural penalties (architecture §11): the overlap ceiling `2n/(n+1)`, and a 256-token chunk routing ~all experts per layer ⇒ ~n× re-reads of non-resident bytes. Cost-comparison gate; bench at n≥16 (≥4k tokens); pp gate ≥1.5×, evaluated independently of the tg verdict. **EP prefill plausibly subsumes P2 entirely** (§3) — P0 decides. | pp ceiling 1.88× at n=16; real gain contingent on P0 |
| **P3 — expert parallelism (EP)** | Both hosts compute routed experts **concurrently**; head keeps attention + KV; tail becomes a stateless expert server. Partition file HELLO-digest-checked, `max_t`-aware (head KV grows with context). **Prefill keeps whole-prompt batch-union** — no chunking penalty — with ~2× on expert GEMMs and misses split across two disks. **PP and EP are per-session exclusive topologies** (different tail resident sets, architecture §12). | tg ~1.3× floor to ~1.9× if the residency projection holds; **pp ~1.6–1.9× without P2's penalties** — architecture §3 |

Backlog (not scheduled): Windows/Winsock transport, multi-slot `serve`, warm
KV persistence across both halves, >2 nodes, FWD-embedded DSA selection
(lifting the split-placement constraint).

## Strategic note: why not M1 → EP directly?

An honest alternative exists: build only the transport (M1) and jump straight
to EP, skipping P1's engine surgery (KV split, layer-range loading, remote
output head) — parts of which EP later reverts. We keep the staged path
because (a) P1 is the smallest end-to-end system in which the transport,
handshake, failure model, and the byte-exact test harness can be validated
against a live model, (b) P1.5 can be a shippable intermediate artifact while
EP is built (note P1.5's DRAFT/piggyback machinery does *not* carry into P3:
under EP the embed, lm_head, final hidden, and MTP head are all head-side, so
the draft loop is head-local and only the MTP layer's experts ride MOE_FWD
like any other layer's; and P2's prefill rationale is itself conditional —
§3's EP-prefill term may subsume it, P0 decides), and
(c) each stage is a reviewable PR per `CONTRIBUTING.md`. The cost of that
choice is bounded by the go/no-go gates: if P1+P1.5 measures below 1.15× the
single-host baseline, PP does not ship as a decode mode (only P2's
independently-gated prefill pipelining can still ship) and EP proceeds on the
M1 transport alone. What carries from P1 to P3: transport, framing, HELLO
identity checks, idle/takeover semantics, failure model, benchmark harness,
and the layer/tensor-subset loader (EP's experts-only tail mode is a variant
of it). What P3 reverts: KV splitting, remote output head, the
`layers_forward_rows` cut.

## Non-goals

- True tensor parallelism (sharding a single matmul across hosts): per-layer
  all-reduce granularity buys nothing over EP here and fights the engine's
  whole-expert placement design.
- NCCL/MPI/RDMA dependencies: the transport is plain TCP; the default build
  keeps zero dependencies and identical behavior with the feature unset.
