"""M0 measurement tools (docs/distributed plan.md M0).

sim_expert_cache.py: trace parsing (call grouping, batch-union), pin selection,
LRU capacity/eviction, and the end-to-end mode reports at two deterministic
anchors (everything resident -> 100% warm hit; zero capacity -> 0%).
PREFILL_CHUNK: the engine banner appears iff the env is set (needs the built
glm binary; skipped otherwise — the byte-level chunked-reference gate is M6's,
not M0's).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from tools.sim_expert_cache import Host, parse_traces  # noqa: E402

SIM = HERE / "tools" / "sim_expert_cache.py"
GLM = HERE / ("glm.exe" if os.name == "nt" else "glm")


def write_trace(path, lines):
    path.write_text("\n".join(lines) + "\n")


class ParseTracesTest(unittest.TestCase):
    def test_call_grouping_union_freq(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "trace.txt"
            write_trace(p, [
                "0 0 3 1:0.5 2:0.5",
                "0 1 3 2:0.5 3:0.5",   # same call: 2 is unioned once
                "1 0 4 7:1.0",
                "garbage line",         # ignored (fewer than 4 fields)
            ])
            calls, freq, layers = parse_traces([str(p)])
        self.assertEqual(calls, [(3, 2, [1, 2, 3]), (4, 1, [7])])
        self.assertEqual(freq[(3, 2)], 2)   # per-position count, not union
        self.assertEqual(freq[(3, 1)], 1)
        self.assertEqual(layers, [3, 4])


class HostTest(unittest.TestCase):
    def host(self, capacity_b, pin_b, freq):
        owned = {(0, e) for e in range(4)}
        return Host("h", owned, capacity_b, pin_b, freq, lambda L: 1.0, [0])

    def test_pin_is_top_frequency_within_budget(self):
        h = self.host(capacity_b=2.0, pin_b=1.0, freq={(0, 0): 10, (0, 1): 1})
        self.assertEqual(h.pin, {(0, 0)})
        self.assertEqual(h.slots[0], 1)          # remaining budget -> 1 LRU slot

    def test_lru_eviction_and_pin_hits(self):
        h = self.host(capacity_b=2.0, pin_b=1.0, freq={(0, 0): 10, (0, 1): 1})
        h.access(0, [0], False, False)           # pinned -> hit
        h.access(0, [1], False, False)           # miss, cached
        h.access(0, [1], False, False)           # hit
        h.access(0, [2], False, False)           # miss, evicts 1 (1 slot)
        h.access(0, [1], False, False)           # miss again
        self.assertEqual(h.tot, [2, 3])
        self.assertEqual(h.miss_bytes, 3.0)

    def test_zero_capacity_never_hits(self):
        h = self.host(capacity_b=0.0, pin_b=0.0, freq={})
        for _ in range(3):
            h.access(0, [1], True, True)
        self.assertEqual(h.tot, [0, 3])
        self.assertEqual(h.warm, [0, 3])

    def test_decode_and_warm_counters(self):
        h = self.host(capacity_b=4.0, pin_b=0.0, freq={})
        h.access(0, [1], True, False)            # decode, cold half
        h.access(0, [1], True, True)             # decode, warm half
        h.access(0, [2], False, True)            # prefill-class: not in dec/warm
        self.assertEqual(h.dec, [1, 1])
        self.assertEqual(h.warm, [1, 0])


class EndToEndTest(unittest.TestCase):
    """Run the CLI on a synthetic trace and check the JSON summary."""

    def run_sim(self, trace, *args):
        r = subprocess.run(
            [sys.executable, str(SIM), str(trace), "--json", "--mtp-layer", "-1",
             *args],
            text=True, capture_output=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        js = r.stdout[r.stdout.index("\n{") + 1:]
        return json.loads(js), r.stdout

    def trace_file(self, d):
        # layers 3,4 x 4 experts; one prefill-class call (16 positions) per
        # layer, then 40 decode forwards cycling every expert.
        lines, call = [], 0
        for L in (3, 4):
            for s in range(16):
                lines.append(f"{call} {s} {L} {s % 4}:0.5")
            call += 1
        for t in range(40):
            for L in (3, 4):
                lines.append(f"{call} 0 {L} {t % 4}:0.9")
                call += 1
        p = Path(d) / "trace.txt"
        write_trace(p, lines)
        return p

    def test_everything_resident_hits_warm_100(self):
        with tempfile.TemporaryDirectory() as d:
            out, text = self.run_sim(
                self.trace_file(d), "--expert-mb", "0.001",
                "--capacity-gb", "1", "--pin-gb", "0", "--experts", "4")
        for mode in ("single", "pp", "ep"):
            self.assertIn(mode, out)
            self.assertEqual(out[mode]["combined"]["warm_decode_hit"], 100.0)
        self.assertIn("the section-3 projection stands", text)

    def test_zero_capacity_hits_0(self):
        with tempfile.TemporaryDirectory() as d:
            out, text = self.run_sim(
                self.trace_file(d), "--expert-mb", "0.001",
                "--capacity-gb", "0", "--pin-gb", "0", "--experts", "4")
        for mode in ("single", "pp", "ep"):
            self.assertEqual(out[mode]["combined"]["hit"], 0.0)
        self.assertIn("rescope EP-first", text)

    def test_pp_split_partitions_layers(self):
        with tempfile.TemporaryDirectory() as d:
            out, _ = self.run_sim(
                self.trace_file(d), "--mode", "pp", "--split", "4",
                "--expert-mb", "0.001", "--capacity-gb", "1", "--experts", "4")
        hosts = out["pp"]["hosts"]
        self.assertEqual(set(hosts), {"head", "tail"})


class PrefillChunkBannerTest(unittest.TestCase):
    """PREFILL_CHUNK default-off contract: no banner unless the env is set.

    Uses a bogus SNAP dir — the engine parses env (and prints the banner)
    before model load fails, so no model is needed. Skipped when the glm
    binary isn't built.
    """

    @unittest.skipUnless(GLM.exists(), "glm binary not built")
    def test_banner_iff_env_set(self):
        with tempfile.TemporaryDirectory() as d:
            base = {**os.environ, "SNAP": d, "COLI_OMP_TUNED": "1"}
            off = subprocess.run([str(GLM)], env=base, text=True,
                                 capture_output=True, timeout=60)
            on = subprocess.run([str(GLM)],
                                env={**base, "PREFILL_CHUNK": "64"}, text=True,
                                capture_output=True, timeout=60)
        self.assertNotIn("[PREFILL_CHUNK]", off.stderr)
        self.assertIn("[PREFILL_CHUNK]", on.stderr)
        self.assertNotEqual(on.returncode, 0)    # bogus SNAP still fails load


if __name__ == "__main__":
    unittest.main()
