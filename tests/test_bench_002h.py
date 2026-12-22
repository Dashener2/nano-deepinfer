import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path

from benchmarks.bench_002c import drive_round
from benchmarks.bench_002f import gdn_mode, steady_rate
from benchmarks.bench_002h import G, calibrate, config, inputs, protocol, schedule
from benchmarks.verify_002h import fingerprint, replay, verify
from minideepinfer.batch_engine import BatchEngine
from tests.test_arrivals_time import FakeClock, SlowRunner


class DeadlineTests(unittest.TestCase):
    def test_steady_rate_ignores_prefill(self):
        def sample(offset):
            return dict(
                requests={
                    key: dict(delivery_ms=[offset + 50 * i for i in range(65)]) for key in range(3)
                },
                elapsed_ms=offset + 3200,
            )

        a, b = sample(100), sample(1000)
        self.assertEqual(steady_rate(a), 60)
        self.assertEqual(steady_rate(a), steady_rate(b))
        self.assertNotEqual(195000 / a["elapsed_ms"], 195000 / b["elapsed_ms"])

    def test_restores_environment(self):
        original = os.getenv("QWEN35_GDN_BATCHED")
        with self.assertRaises(RuntimeError), gdn_mode("G1"):
            raise RuntimeError()
        self.assertEqual(os.getenv("QWEN35_GDN_BATCHED"), original)
        with self.assertRaises(ValueError):
            config("typo")

    def test_slack_wait_fairness_and_release(self):
        clock = FakeClock()
        events = []
        engine = BatchEngine(
            SlowRunner(clock),
            512,
            3,
            128,
            True,
            prefill_policy="deadline",
            clock_ns=clock.clock,
            deadline_costs={(1, 8): 41, (1, 2): 25},
            decision_observer=lambda key, v: events.append(v) if key == "deadline" else None,
        )
        d = engine.submit([3], 20)
        engine.step()
        a, b = [engine.submit([4] * 96, 2) for _ in range(2)]
        engine.step()
        self.assertEqual(a.num_cached_tokens, 8)
        clock.advance(14)
        engine.step()
        self.assertEqual(b.num_cached_tokens, 2)
        self.assertGreater(engine._costs[1, 8], 41)
        for _ in range(4):
            clock.advance(51)
            engine.step()
        self.assertIn("deadline_wait", [v["reason"]["reason"] for v in events])
        self.assertEqual(events[-1]["reason"]["reason"], "forced_fairness")
        self.assertEqual(a.num_cached_tokens, 9)
        engine.cancel(d.request_id)
        engine.step()
        self.assertEqual(events[-1]["budget"], 128)
        list(engine.run())
        self.assertFalse(engine._prefill_wait_rounds or engine._delivered_ns)
        self.assertEqual(engine.cache.free_count, 512)

    def test_failed_execution_releases_deadline_state(self):
        clock = FakeClock()
        runner = SlowRunner(clock)
        engine = BatchEngine(runner, 64, 2, 8, True, prefill_policy="deadline", clock_ns=clock.clock)
        engine.submit([1], 5)
        engine.step()
        engine.submit([2] * 10, 2)

        def fail(steps):
            raise RuntimeError("injected failure")

        runner.run_batch = fail
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            engine.step()
        self.assertFalse(engine._delivered_ns or engine._prefill_wait_rounds)
        self.assertEqual(engine.cache.free_count, 64)

    def test_blocked_head_and_watchdog(self):
        for capacity, seq in [(12, 3), (512, 1)]:
            clock = FakeClock()
            engine = BatchEngine(
                SlowRunner(clock),
                capacity,
                seq,
                8,
                True,
                prefill_policy="deadline",
                clock_ns=clock.clock,
            )
            engine.submit([1] * 6, 4)
            b = engine.submit([2] * 6, 4)
            engine.step()
            self.assertEqual(b.num_cached_tokens, 0)
            list(engine.run())
            self.assertEqual(len(b.output_ids), 4)
        with self.assertRaisesRegex(ValueError, "logical arrivals"):
            drive_round(SlowRunner(clock), inputs("formal")[1:], clock=clock.clock)


def synthetic(scene, params, tables):
    group, index, g, mode = params
    clock = FakeClock()
    paths = {}
    seen = set()

    class Runner(SlowRunner):
        def run_batch(self, steps):
            if g == "G0":
                path = "disabled"
            elif any(len(s.input_ids) > 1 for s in steps):
                path = "multi"
            else:
                path = "batched" if all(s.request_id in seen for s in steps) else "cold"
            paths["0"] = path
            seen.update(s.request_id for s in steps)
            return super().run_batch(steps)

    costs = tables[g] if mode == "Deadline" else {}
    row = drive_round(
        Runner(clock),
        inputs(scene),
        clock=clock.clock,
        sleep=clock.sleep,
        path_events=paths,
        deadline_costs=costs,
        **config(mode),
    )
    row.update(
        scene=scene,
        group=group,
        index=index,
        gdn=g,
        mode=mode,
        costs=sorted([n, k, v] for (n, k), v in costs.items()),
    )
    if scene.startswith("pure"):
        row["steady"] = steady_rate(row)
    return row


class ReplayTests(unittest.TestCase):
    def test_reject_corruption(self):
        for scene, mode, mutate in [
            ("pure3", "OFF", lambda r: r.update(steady=0)),
            ("pure3", "OFF", lambda r: r["rounds"][1].update(paths={})),
            ("formal", "FIFO", lambda r: r.update(mode="OFF")),
            ("formal", "Deadline", lambda r: r.update(output_tokens_per_s=-1)),
            ("formal", "Deadline", lambda r: r["outputs"]["decode"].pop()),
            ("formal", "cap16", lambda r: r["requests"]["decode"].update(p95_itl_ms=-1)),
        ]:
            with self.subTest(scene=scene, mode=mode):
                r = synthetic(scene, (0, 0, "G1", mode), {"G1": {}})
                replay(r, ["0"])
                mutate(r)
                with self.assertRaises(ValueError):
                    replay(r, ["0"])

    def test_entire_protocol_and_missing_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = dict(
                revision="a" * 40,
                source=fingerprint(),
                layers=["0"],
                device="npu:fixture",
                workloads={name: inputs(name) for name, *_ in protocol()},
                hardware="fixture",
                model_config="b" * 64,
                dtype="float32",
                threads=1,
            )
            (folder / "meta.json").write_text(json.dumps(meta))
            costs = {g: {} for g in G}
            for scene, configs, warm, repeats in protocol():
                rows = [synthetic(scene, params, costs) for params in schedule(configs, warm, repeats)]
                with gzip.open(folder / (scene + ".jsonl.gz"), "wt") as out:
                    for row in rows:
                        out.write(json.dumps(row) + "\n")
                if scene == "calibration":
                    costs = calibrate(rows)
            self.assertEqual(len(verify(folder)), 7)
            p = folder / "calibration.jsonl.gz"
            with gzip.open(p, "rt") as f:
                kept = [line for line in f if json.loads(line)["mode"] != "cap4"]
            with gzip.open(p, "wt") as out:
                out.writelines(kept)
            with self.assertRaises(ValueError):
                verify(folder)
