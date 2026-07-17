#!/usr/bin/env python3
"""Replay a ROUTE_TRACE against pin+LRU at parameterized capacity (plan.md M0(a)).

The distributed design's load-bearing assumption (docs/distributed/architecture.md
§3) is a one-datapoint extrapolation: #136 measured 83% decode hit at ~27% expert
capacity; the two-host budget (~55% capacity) is *projected* to reach 93-97%.
This tool replaces the projection with a measurement: collect a routing trace
during normal single-host decode (ROUTE_TRACE=<file>, order-preserving — the
frequencies STATS records lose the order an LRU simulation needs), then replay
it here against a pin + per-layer-LRU cache at any capacity.

Input: one or more ROUTE_TRACE files ("call pos layer id:gate ...", one line per
(position, layer); `call` groups the lines of one moe() invocation). Multiple
files replay sequentially as one session (LRU persists; pin is learned from all).

Cache model (mirrors the engine):
  - accesses are per-call batch-unions (an expert used by many positions of one
    forward is loaded once — c/glm.c moe() FASE B);
  - pin: top experts by trace frequency, globally ranked, within --pin-gb
    (analog of a converged PIN=auto from accumulated .coli_usage — favorable,
    stated in the output);
  - LRU: remaining capacity split evenly across the host's expert layers
    (approximation of the engine's per-layer ecache under a global budget);
  - the MTP head layer's experts (int8) cost 2x bytes (--mtp-layer, default 78).

Modes (--mode, default all):
  single  one host, all layers — calibrate: run at the traced host's real budget
          and compare the simulated hit to the session's measured hit rate.
  pp      layer split at --split (default: balanced expert-layer count); each
          host serves only its layers at --capacity-gb each.
  ep      (layer,expert) partition, trace-heat balanced greedy; each host serves
          only its partition at --capacity-gb each.

Readout (plan.md M0 thresholds, on the warm decode hit): >=93% proceed /
88-93% decide before M2 / <88% rescope EP-first.

Usage:
  python3 tools/sim_expert_cache.py trace.txt [trace2.txt ...] \\
      --capacity-gb 100 --owned-gb 185
"""
import argparse
import json
import sys
from collections import OrderedDict, defaultdict


def parse_traces(paths):
    """-> (calls, freq, layers) where calls = [(layer, npos, [union ids])] in
    replay order, freq[(layer, eid)] = per-position selection count (eusage
    analog), layers = sorted distinct layer ids."""
    calls = []
    freq = defaultdict(int)
    layers = set()
    for path in paths:
        cur_key, cur_layer, cur_union, cur_seen, cur_npos = None, -1, [], set(), 0
        def flush():
            if cur_key is not None:
                calls.append((cur_layer, cur_npos, cur_union))
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) < 4:
                    continue
                call, layer = int(p[0]), int(p[2])
                ids = [int(t.split(":")[0]) for t in p[3:]]
                if call != cur_key:
                    flush()
                    cur_key, cur_layer, cur_union, cur_seen, cur_npos = call, layer, [], set(), 0
                cur_npos += 1
                layers.add(layer)
                for e in ids:
                    freq[(layer, e)] += 1
                    if e not in cur_seen:
                        cur_seen.add(e)
                        cur_union.append(e)
        flush()
        print(f"{path}: {len(calls)} calls so far", file=sys.stderr)
    return calls, freq, sorted(layers)


class Host:
    """Pin + per-layer LRU over an owned (layer, eid) set."""

    def __init__(self, name, owned, capacity_b, pin_b, freq, bytes_of, owned_layers):
        self.name = name
        self.owned = owned                       # set of (layer, eid)
        self.bytes_of = bytes_of
        # pin: global frequency ranking within the pin budget
        self.pin = set()
        used = 0
        for key in sorted((k for k in owned if freq.get(k, 0) > 0),
                          key=lambda k: (-freq[k], k)):
            b = bytes_of(key[0])
            if used + b > pin_b:
                continue
            used += b
            self.pin.add(key)
        self.pin_bytes = used
        # LRU: per-layer even split of the remaining budget
        lru_b = max(0, capacity_b - used)
        self.slots = {}
        nl = max(1, len(owned_layers))
        for L in owned_layers:
            self.slots[L] = int(lru_b / nl // bytes_of(L))
        self.lru = {L: OrderedDict() for L in owned_layers}
        self.capacity_b = capacity_b
        # counters: [hits, misses] overall / decode / warm-decode; miss bytes
        self.tot = [0, 0]
        self.dec = [0, 0]
        self.warm = [0, 0]
        self.miss_bytes = 0

    def access(self, layer, eids, is_decode, is_warm):
        lru = self.lru[layer]
        cap = self.slots[layer]
        for e in eids:
            key = (layer, e)
            if key in self.pin:
                hit = True
            elif e in lru:
                lru.move_to_end(e)
                hit = True
            else:
                hit = False
                if cap > 0:
                    lru[e] = True
                    if len(lru) > cap:
                        lru.popitem(last=False)
                self.miss_bytes += self.bytes_of(layer)
            i = 0 if hit else 1
            self.tot[i] += 1
            if is_decode:
                self.dec[i] += 1
                if is_warm:
                    self.warm[i] += 1

    def resident_units(self):
        return len(self.pin) + sum(self.slots.values())


def rate(c):
    return 100.0 * c[0] / (c[0] + c[1]) if c[0] + c[1] else float("nan")


def report(mode, hosts, out):
    tot = [sum(h.tot[i] for h in hosts) for i in (0, 1)]
    dec = [sum(h.dec[i] for h in hosts) for i in (0, 1)]
    warm = [sum(h.warm[i] for h in hosts) for i in (0, 1)]
    print(f"\n=== mode {mode} ===")
    for h in hosts:
        per_layer = defaultdict(int)
        for (L, _e) in h.owned:
            per_layer[L] += 1
        owned_b = sum(h.bytes_of(L) * n for L, n in per_layer.items())
        res = 100.0 * min(1.0, h.resident_units() / max(1, len(h.owned)))
        print(f"  {h.name:8s} capacity {h.capacity_b/1e9:6.1f} GB "
              f"(pin {h.pin_bytes/1e9:.1f} GB, {len(h.pin)} experts) | "
              f"owned {len(h.owned)} experts ({owned_b/1e9:.1f} GB) | "
              f"~{res:.0f}% capacity residency")
    for h in hosts:
        print(f"  {h.name:8s} hit {rate(h.tot):5.1f}% | decode {rate(h.dec):5.1f}% | "
              f"warm decode {rate(h.warm):5.1f}% | miss I/O {h.miss_bytes/1e9:.1f} GB")
    print(f"  {'combined':8s} hit {rate(tot):5.1f}% | decode {rate(dec):5.1f}% | "
          f"warm decode {rate(warm):5.1f}%")
    wd = rate(warm)
    if mode != "single":
        if wd >= 93.0:
            verdict = ">=93%: the section-3 projection stands - proceed"
        elif wd >= 88.0:
            verdict = "88-93%: P1.5 sits on the 1.15x ship gate - decide before M2"
        else:
            verdict = "<88%: rescope EP-first (disk term stays dominant)"
        print(f"  readout (plan.md M0): warm decode hit {wd:.1f}% -> {verdict}")
    out[mode] = {
        "hosts": {h.name: {"hit": rate(h.tot), "decode_hit": rate(h.dec),
                           "warm_decode_hit": rate(h.warm),
                           "miss_gb": h.miss_bytes / 1e9,
                           "pin_experts": len(h.pin),
                           "lru_slots": sum(h.slots.values())} for h in hosts},
        "combined": {"hit": rate(tot), "decode_hit": rate(dec),
                     "warm_decode_hit": rate(warm)},
    }


def replay(calls, hosts_for, decode_smax, warm_from):
    for seq, (layer, npos, union) in enumerate(calls):
        is_decode = npos <= decode_smax
        is_warm = seq >= warm_from
        for host, eids in hosts_for(layer, union):
            if eids:
                host.access(layer, eids, is_decode, is_warm)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+", help="ROUTE_TRACE file(s), replayed in order")
    ap.add_argument("--capacity-gb", type=float, default=100.0,
                    help="per-host expert budget (pin+LRU), GB [100]")
    ap.add_argument("--pin-gb", type=float, default=10.0,
                    help="pin budget within capacity (engine PIN_GB default) [10]")
    ap.add_argument("--owned-gb", type=float, default=0.0,
                    help="one PP host's owned expert set, GB (=> model is 2x this); "
                         "used to derive per-expert bytes")
    ap.add_argument("--model-gb", type=float, default=0.0,
                    help="full routed-expert set, GB; overrides --owned-gb derivation")
    ap.add_argument("--expert-mb", type=float, default=0.0,
                    help="per-expert MB (main layers); overrides both derivations "
                         "[derived, fallback 19.0]")
    ap.add_argument("--experts", type=int, default=256, help="experts per layer [256]")
    ap.add_argument("--mtp-layer", type=int, default=78,
                    help="MTP head layer id (int8 experts, 2x bytes); -1 disables [78]")
    ap.add_argument("--split", type=int, default=0,
                    help="pp: first tail layer [balanced expert-layer count]")
    ap.add_argument("--mode", choices=["all", "single", "pp", "ep"], default="all")
    ap.add_argument("--decode-smax", type=int, default=8,
                    help="calls with <= this many positions count as decode [8]")
    ap.add_argument("--warm-frac", type=float, default=0.5,
                    help="fraction of the call stream before 'warm' accounting [0.5]")
    ap.add_argument("--json", action="store_true", help="also print a JSON summary")
    args = ap.parse_args()

    calls, freq, layers = parse_traces(args.traces)
    if not calls:
        sys.exit("no calls parsed — is this a ROUTE_TRACE file?")
    E = args.experts
    top = max(e for (_, e) in freq)
    if top >= E:
        print(f"warning: expert id {top} >= --experts {E}; raising to {top+1}",
              file=sys.stderr)
        E = top + 1

    def bytes_of_mb(mb):
        return lambda L: mb * 1e6 * (2 if L == args.mtp_layer else 1)

    units = sum(2 if L == args.mtp_layer else 1 for L in layers) * E
    if args.expert_mb > 0:
        expert_mb = args.expert_mb
    elif args.model_gb > 0:
        expert_mb = args.model_gb * 1e3 / units
    elif args.owned_gb > 0:
        expert_mb = 2 * args.owned_gb * 1e3 / units
    else:
        expert_mb = 19.0
    bytes_of = bytes_of_mb(expert_mb)
    cap_b = args.capacity_gb * 1e9
    pin_b = min(args.pin_gb * 1e9, cap_b)
    warm_from = int(len(calls) * args.warm_frac)

    npos_decode = sum(1 for (_, n, _) in calls if n <= args.decode_smax)
    print(f"trace: {len(calls)} moe calls ({npos_decode} decode-class, "
          f"S<={args.decode_smax}) over {len(layers)} expert layers | "
          f"expert ~{expert_mb:.1f} MB | warm accounting from call {warm_from}",
          file=sys.stderr)
    print("note: pin is trace-learned (a converged PIN=auto) - a cold-history "
          "session pins worse; LRU budget splits evenly per layer.", file=sys.stderr)

    out = {"expert_mb": expert_mb, "calls": len(calls), "layers": len(layers)}
    modes = [args.mode] if args.mode != "all" else ["single", "pp", "ep"]

    if "single" in modes:
        h = Host("host", {(L, e) for L in layers for e in range(E)},
                 cap_b, pin_b, freq, bytes_of, layers)
        replay(calls, lambda L, u: [(h, u)], args.decode_smax, warm_from)
        report("single", [h], out)

    if "pp" in modes:
        split = args.split if args.split > 0 else layers[len(layers) // 2]
        head_L = [L for L in layers if L < split]
        tail_L = [L for L in layers if L >= split]
        if not head_L or not tail_L:
            sys.exit(f"pp: split {split} leaves one host without layers "
                     f"(trace layers {layers[0]}..{layers[-1]})")
        hh = Host("head", {(L, e) for L in head_L for e in range(E)},
                  cap_b, pin_b, freq, bytes_of, head_L)
        ht = Host("tail", {(L, e) for L in tail_L for e in range(E)},
                  cap_b, pin_b, freq, bytes_of, tail_L)
        replay(calls, lambda L, u: [(hh if L < split else ht, u)],
               args.decode_smax, warm_from)
        print(f"\npp split={split}: head {head_L[0]}..{head_L[-1]} "
              f"({len(head_L)} expert layers), tail {tail_L[0]}..{tail_L[-1]} "
              f"({len(tail_L)})")
        report("pp", [hh, ht], out)

    if "ep" in modes:
        # heat-balanced greedy partition over the full universe (cold experts
        # alternate) — capacity-aware refinement is M7's partition tool, not this.
        part = {}
        heat = [0, 0]
        nassigned = [0, 0]
        universe = [(L, e) for L in layers for e in range(E)]
        for key in sorted(universe, key=lambda k: (-freq.get(k, 0), k)):
            if freq.get(key, 0) > 0:
                w = 0 if heat[0] <= heat[1] else 1
                heat[w] += freq[key]
            else:
                w = 0 if nassigned[0] <= nassigned[1] else 1
            part[key] = w
            nassigned[w] += 1
        hs = [Host("host0", {k for k, w in part.items() if w == 0},
                   cap_b, pin_b, freq, bytes_of, layers),
              Host("host1", {k for k, w in part.items() if w == 1},
                   cap_b, pin_b, freq, bytes_of, layers)]
        replay(calls,
               lambda L, u: [(hs[0], [e for e in u if part[(L, e)] == 0]),
                             (hs[1], [e for e in u if part[(L, e)] == 1])],
               args.decode_smax, warm_from)
        report("ep", hs, out)

    if args.json:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
