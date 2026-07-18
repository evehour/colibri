# Workflow — developing, validating, deploying

Companion to [plan.md](plan.md). Everything here works without the 370 GB
model until the deployment section.
Revision 6 changes: §3 gains "Fresh-machine bootstrap" — toolchain install,
pinned-commit clone, build, and the tiny-oracle validation gate for a Spark
with nothing prepared, ahead of the existing network/build steps.
Revision 5 changes: new §0 — the Phase 0 (plan.md M0) recipe: both
load-bearing assumptions measured on one host with zero transport code;
pp bench length respecified to n≥16 chunks (≥4k tokens).
Revision 4 changes: positive splits derived from the oracle's indexer map
(the rev-3 hardcoded list contradicted the example map); P3 note on the
usage-growth smoke gate.

## 0. Phase 0 — measure the two load-bearing assumptions first (plan.md M0)

**Full operational procedure: [../runbooks/m0-assumption-check.md](../runbooks/m0-assumption-check.md)**
(prerequisites, tool specs, measurement matrix, decision tables, doc-update
list). The sketch below is the summary; the runbook is authoritative.

Runs on one existing host (ideally the #136-class Spark; any host with a
similar RAM:model ratio works). No `pp.h`, no second machine.

```bash
# (a) residency→hit projection — collect a routing trace during normal decode
#     (ROUTE_TRACE already exists in the engine; text format, one line per
#      position/layer — see ENVIRONMENT.md):
ROUTE_TRACE=trace.txt COLI_MODEL=/nvme/glm52_i4 ./coli run --ngen 64 "<prompt>"
# ...several diverse prompts; then replay against pin+LRU at PP/EP capacities
#    (tool lives in c/tools/; --mode single at the host's real budget first, to
#     calibrate against the session's measured hit rate):
python c/tools/sim_expert_cache.py trace.txt --capacity-gb 100 --owned-gb 185
#   readout thresholds (plan.md M0): ≥93% proceed / 88–93% decide / <88% rescope EP-first

# (b) chunk re-read penalty — single-process chunked-prefill A/B (test mode;
#     the PROFILO PREFILL line prints pp tok/s + expert loads side by side):
PREFILL_CHUNK=256 COLI_MODEL=... ./coli run "<4k-token prompt>"   # n=16
PREFILL_CHUNK=0   COLI_MODEL=... ./coli run "<same prompt>"      # unchunked baseline
#   compare expert-load counts + prefill time, warm and cold (architecture §11
#   predicts ~n× re-reads of non-resident bytes for the chunked run)
```

The M0 exit decision (P2 keep/drop, incl. the §3 EP-prefill comparison) lands
in an issue before M1 starts.
Revision 3 changes: mixed FULL/SHARED indexer map required in the oracle
(an all-FULL oracle makes the SHARED-split negative test vacuous); go/no-go
protocol gains the 1.15× margin and separate tg/pp verdicts; M7 default-mode
measurement spec.

## 1. Development loop (one machine, no model)

Protocol/codec work (M1) needs no model:

```bash
cd c
make test-c            # includes tests/test_pp_proto (loopback socket; Linux/macOS — P1 transport is POSIX-only)
```

Engine work (M2+) uses the **tiny oracle model** (2.4 MB, real architecture).
For PP it must be generated with (a) a small DSA `index_topk` (e.g. 8) so
top-k selection genuinely prunes keys inside a 32-token TF run — otherwise
the §6 bug class is invisible to a byte-compare — and (b) an **explicit mixed
FULL/SHARED indexer map**: with an all-FULL map the SHARED-split negative
test would refuse nothing and verify nothing (see plan.md M3):

```bash
pip install torch transformers safetensors huggingface_hub
python tools/make_glm_oracle.py --index-topk 8 --index-map full,shared,shared  # flags added in M3

# terminal 1 — tail (layers [split..end] + output head):
COLI_PP_LISTEN=9911 COLI_PP_SPLIT=3 SNAP=./glm_tiny ./glm 64 16 16

# terminal 2 — head, TF oracle through the pipe:
COLI_PP_PEER=127.0.0.1:9911 COLI_PP_SPLIT=3 SNAP=./glm_tiny TF=1 ./glm 64 16 16
#   expect: "32/32 positions", byte-identical to the single-process run
```

With the example period-3 map, FULL layers are 0, 3, 6, … — so `split=3`
above is a *positive* case, while `split=1` (SHARED) is the *refusal* case.

`tests/test_pp_loopback.py` automates this (spawn tail, run head, compare to a
single-process reference; skips when `glm_tiny` is absent) and additionally
asserts:

- positive splits **derived from the oracle's indexer map** (first / middle /
  last FULL layers) all pass — derived, not hardcoded, so the list cannot
  contradict the map (plan.md M3);
- tail-side `sel active` counters are **nonzero** during the run (selection
  actually pruned keys — the comparison had teeth);
- a SHARED-layer split refuses startup;
- a bit-flipped model copy and a mismatched kernel fingerprint refuse HELLO.

## 2. Validation gates (every milestone)

1. `make check` — portable build + C + Python tests, zero warnings.
2. Exactness at the milestone's own bar (plan.md): byte-identical for P1
   (vs single-process) and P1.5 (vs single-process **MTP-on** with pinned
   drafts); P2 byte-identical vs the **identically chunked** single-process
   reference (never vs unchunked — architecture §11); P3 `PP_EXACT=1`
   byte-identical + the quantified default-mode gates (plan.md M7:
   fixed-prompt greedy agreement over ≥20 prompts × 64 tokens, bench at
   `--limit ≥400`).
3. Default-behavior guard: full suite with no `COLI_PP_*` set.
4. Real-model smoke when hardware is available: one `coli chat` turn, stats
   line sane, `.coli_usage` grows on **both** hosts. (Under P3 the tail never
   routes — this gate is satisfied via the tail's MOE_FWD usage recording,
   plan.md M7; a P3 tail whose usage stalls is a bug, not an expected
   exception.)

## 3. Two-Spark deployment

### Fresh-machine bootstrap (per host)

Starting point: a bare DGX Spark with nothing beyond the factory Ubuntu image
— no toolchain, no clone, no model. Run this on **both** hosts before
"Network" below; it ends where the "Build & run" section picks up.

```bash
# 1) build toolchain. python3 is only needed for the coli CLI wrapper, the
#    tiny-oracle self-test below, and the model converter — the engine
#    itself is dependency-free pure C (README "The idea"):
sudo apt update
sudo apt install -y build-essential git python3 python3-pip

# 2) clone at the exact commit both hosts will run. Pin a commit rather than
#    a branch tip: the HELLO kernel fingerprint (architecture.md §5) refuses
#    a mismatched build, so "both hosts pulled main separately" is exactly
#    the failure mode HELLO exists to catch, and it's cheaper to avoid than
#    to debug from a refused handshake.
git clone https://github.com/JustVugg/colibri.git
cd colibri && git checkout <commit-or-tag>

# 3) build. ARCH=native unlocks the i8mm SMMLA int8/int4 kernels on Grace
#    cores (see "Build & run" below); ./setup.sh checks gcc/OpenMP first and
#    self-tests against the tiny oracle if glm_tiny/ is already present:
cd c && ./setup.sh

# 4) full validation gate before trusting the build for a benchmark (plan.md
#    "every milestone" contract, §2 above): the tiny oracle (2.4 MB, real
#    architecture) needs a one-time python setup. Use test-c/test-python, not
#    `make check` — check rebuilds a portable (non-native) glm first, which
#    would silently replace the ARCH=native binary from step 3.
pip install --user torch transformers safetensors huggingface_hub
python3 tools/make_glm_oracle.py
make test-c && make test-python
SNAP=./glm_tiny TF=1 ./glm 64 16 16     # expect "32/32 positions"

# 5) confirm both hosts agree before wiring the network — catches a stray
#    uncommitted patch or a checkout drift now, which is cheaper than
#    debugging it from a HELLO rejection later:
git rev-parse HEAD                       # must match on both hosts
```

Optional: GB10's Blackwell GPU is not required (the engine streams experts on
CPU by default) but can be added as a resident-expert tier with `make glm
CUDA=1` — see the README CUDA section. Not exercised by anything in this
directory; PP/EP device placement is per-host and orthogonal to the split
(architecture.md §7).

Mount the model's target drive (`/nvme` in the commands below) on both hosts
before "Model placement" next — P1 keeps a full ~370 GB copy per host, so
size accordingly.

### Network

Direct-attach the ConnectX ports, static IPs:

```bash
# host A (head)                              # host B (tail)
sudo ip addr add 10.10.0.1/24 dev enP2p1s0   sudo ip addr add 10.10.0.2/24 dev enP2p1s0
sudo ip link set enP2p1s0 mtu 9000 up        sudo ip link set enP2p1s0 mtu 9000 up
iperf3 -s   # on B; then on A: iperf3 -c 10.10.0.2   # expect ~100+ Gbit/s
```

**Security:** the PP link has no auth or TLS. Bind the tail to the direct-link
address only (`COLI_PP_BIND=10.10.0.2`), never a routable interface. The
OpenAI gateway keeps its own `COLI_API_KEY` story; the PP port is
engine-to-engine plumbing.

### Model placement

P1: full ~370 GB copy per host (each host only reads its own layers —
capacity waste, not a correctness issue). Later: prune each copy to the shard
files covering its layer range; tensors resolve by name on demand (`c/st.h`),
so unreferenced files can be absent. **Both copies must be the same
conversion** — the HELLO weight digest enforces this (the int4- vs
int8-MTP-head mirror mixup of #8/#102 is exactly the failure it exists for).

### Build & run (aarch64, GB10)

Build both hosts from the same commit with the same `ARCH` (the HELLO kernel
fingerprint rejects mixed kernel families):

```bash
# both hosts:
cd c && make glm ARCH=native            # i8mm kernels on Grace cores

# host B (tail) first:
COLI_PP_LISTEN=9911 COLI_PP_BIND=10.10.0.2 COLI_MODEL=/nvme/glm52_i4 ./coli pp-serve

# host A (head):
COLI_PP_PEER=10.10.0.2:9911 COLI_MODEL=/nvme/glm52_i4 ./coli chat
```

Warm both hosts before quoting numbers — each learns its own layer range's
hot experts (`warmup` pattern from the README, per host).

## 4. Benchmark & go/no-go protocol

Per `CONTRIBUTING.md`: commit, exact commands, hardware and storage, warm-up
policy, run count, median. For PP always report, side by side:

- **same-commit single-host baseline, MTP on** — the number PP must beat
  (plan.md M4 gate); a PP result quoted against an MTP-off baseline is
  invalid by construction;
- tg: warm decode tok/s, ≥3 runs, `--ngen 64`, greedy;
- pp: prefill tok/s on a **≥4k-token prompt (n≥16 chunks at chunk 256** —
  at n=4 the overlap ceiling 2n/(n+1)=1.6× sits nearly on the 1.5× gate,
  architecture §11), with **expert-load counts** (chunking must not buy
  overlap by paying more I/O);
- per-host expert hit rate and disk wait — the §3 cost model's residency
  projection (~55% capacity → 93–97% decode hit) is the load-bearing
  assumption; if measured hit didn't rise accordingly, the model is wrong and
  the gain claims reset;
- cumulative socket wait from the head log — must stay <2% of token time.

**Verdicts are separate** (plan.md M4/M6): tg ships PP only at
`tg_PP ≥ 1.15 × tg_single` (parity does not justify a second machine); the pp
verdict (`pp_PP ≥ 1.5 × pp_single`, warm, ≥4k-token prompts / n≥16) is
evaluated independently at M6 — if M6 still exists after the Phase 0
keep/drop decision — and can ship chunked prefill even if the tg gate failed.
Both outcomes and raw numbers land in an issue, per project convention.

## 5. Branch / PR flow

PRs target `dev`, one milestone per PR (`pp/transport`, `pp/engine-split`,
`pp/head-forwarding`, `pp/mtp`, `pp/cli`, `pp/microbatch`, `ep/...`), each
with its targeted validation in the description. Docs in this directory
update in the same PR that changes the behavior they describe;
`ENVIRONMENT.md`/`SETTINGS.md` refresh per `MAINTAINING-DOCS.md` when knobs
land.
