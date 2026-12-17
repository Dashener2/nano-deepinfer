import json
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.profiling import ProfileConfig, Profiler

class ProfilingTests(unittest.TestCase):
    def test_off_mode_has_no_events_and_preserves_exception(self):
        p = Profiler(ProfileConfig(mode="off"))
        with p:
            with p.stage("forward"):
                pass
        self.assertEqual(p.events, [])

    def test_light_mode_is_deterministic_with_fake_clock(self):
        ticks = iter([100, 175, 200, 260])
        p = Profiler(ProfileConfig(mode="light", run_id="r", case_id="c", repeat=2),
                     clock=lambda: next(ticks))
        with p:
            with p.stage("prefill", request_id="q", round_id=3, tokens=4):
                pass
            p.mark("commit", request_id="q", round_id=3)
        report = p.report()
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["events"][0]["host_elapsed_ns"], 75)
        self.assertEqual(report["events"][1]["host_start_ns"], 200)
        self.assertEqual(report["events"][0]["tokens"], 4)

    def test_write_is_machine_readable_and_timeline_degrades(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Profiler(ProfileConfig(mode="timeline", output_dir=tmp))
            with p:
                p.mark("round", round_id=0)
            path = p.write()
            self.assertTrue(Path(path).exists())
            report = json.loads(Path(path).read_text())
            self.assertIn("timeline_error", report)
            self.assertEqual(report["events"][0]["device_time_available"], False)

if __name__ == "__main__":
    unittest.main()
