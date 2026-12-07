"""Fixed-time arrivals: late enqueue still counts against scheduled TTFT."""

import unittest

from minideepinfer.benchmark_arrivals_time import drive_time


class FakeClock:
    def __init__(self):
        self.now = 0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += int(seconds * 1e9)

    def advance(self, ms):
        self.now += int(ms * 1e6)


class SlowRunner:
    def __init__(self, clock):
        self.clock = clock
        self.released = []

    def run_batch(self, steps):
        self.clock.advance(100)
        return tuple(7 if step.is_last_prompt_chunk else None for step in steps)

    def release(self, request_id):
        self.released.append(request_id)


class ArrivalTimeTests(unittest.TestCase):
    def test_arrival_during_a_step_keeps_its_scheduled_timestamp(self):
        clock = FakeClock()
        workload = [
            dict(name="X", prompt_ids=(1, 2, 3, 4), max_new_tokens=2, arrival_ms=0),
            dict(name="Y", prompt_ids=(5, 6, 7, 8), max_new_tokens=2, arrival_ms=50),
        ]
        result = drive_time(SlowRunner(clock), workload, capacity=32, max_num_seqs=2,
                            token_budget=4, chunked_prefill=True, clock=clock.clock,
                            sleep=clock.sleep)
        y = result["requests"]["Y"]
        self.assertEqual(y["scheduled_arrival_ms"], 50)
        self.assertEqual(y["enqueue_ms"], 50)
        self.assertGreaterEqual(y["ttft_ms"], 150)
        self.assertTrue(result["clean"])
        self.assertTrue(result["lengths_ok"])
        self.assertEqual(result["outputs"]["X"], [7, 7])

    def test_same_workload_can_run_under_two_policies(self):
        workload = [
            dict(name="A", prompt_ids=tuple(range(1, 9)), max_new_tokens=2, arrival_ms=0),
            dict(name="B", prompt_ids=tuple(range(20, 28)), max_new_tokens=2, arrival_ms=0),
        ]
        rows = []
        for policy in ("fifo", "round_robin"):
            clock = FakeClock()
            rows.append(drive_time(SlowRunner(clock), workload, capacity=64, max_num_seqs=2,
                                   token_budget=4, chunked_prefill=True, prefill_policy=policy,
                                   clock=clock.clock, sleep=clock.sleep))
        self.assertEqual(rows[0]["outputs"], rows[1]["outputs"])
        self.assertTrue(all(row["lengths_ok"] and row["clean"] for row in rows))


if __name__ == "__main__":
    unittest.main()
