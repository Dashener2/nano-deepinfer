"""Fixed-time arrivals: late enqueue still counts against scheduled TTFT."""

import unittest

from minideepinfer.benchmark_arrivals_time import compare_outputs, drive_time, percentile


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
    def test_admission_reasons(self):
        from benchmarks.metrics import enrich_trial
        for capacity, concurrency, budget, reason in [(6,2,8,'kv_capacity'),(12,1,8,'concurrency'),(12,2,4,'budget')]:
            clock = FakeClock()
            work = [dict(name=n,prompt_ids=(1,2,3,4),max_new_tokens=2,arrival_ms=0) for n in 'ab']
            t = drive_time(SlowRunner(clock),work,capacity=capacity,max_num_seqs=concurrency,
                           token_budget=budget,chunked_prefill=True,clock=clock.clock,sleep=clock.sleep)
            event = t['requests']['b']['admission_events'][0]
            self.assertEqual(event['reason'],reason)
            self.assertEqual(event['available'],capacity-5)
            self.assertEqual(enrich_trial(t)['kv_blocked_requests'],int(reason=='kv_capacity'))
        t = drive_time(SlowRunner(clock),work[:1],capacity=5,max_num_seqs=1,token_budget=4,
                       chunked_prefill=True,clock=clock.clock,sleep=clock.sleep)
        self.assertEqual(enrich_trial(t)['full_rounds'],1)
        self.assertEqual(enrich_trial(t)['kv_blocked_rounds'],0)

    def test_permanent_rejection(self):
        from minideepinfer.batch_engine import BatchEngine
        events = []
        engine = BatchEngine(SlowRunner(FakeClock()),8,1,4,False,
                             decision_observer=lambda rid,d: events.append(d['reason']))
        for n in (9,5):
            with self.assertRaises(ValueError):
                engine.submit((1,)*n,1)
        self.assertEqual(events,['permanent_capacity','permanent_budget'])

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

    def test_output_comparison_is_not_run_without_fifo(self):
        rr = dict(policy="round_robin", outputs={"A": [1]})
        self.assertIsNone(compare_outputs([rr]))
        fifo = dict(policy="fifo", outputs={"A": [1]})
        self.assertTrue(compare_outputs([fifo, rr]))
        self.assertFalse(compare_outputs([fifo, dict(rr, outputs={"A": [2]})]))

    def test_percentile_interpolates(self):
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(percentile([1, 2, 3], 0.0), 1)
        self.assertEqual(percentile([1, 2, 3], 1.0), 3)
        self.assertIsNone(percentile([], 0.95))

    def test_backfill_label_reaches_the_engine(self):
        clock = FakeClock()
        workload = [
            dict(name="A", prompt_ids=(1,), max_new_tokens=1, arrival_ms=0),
            dict(name="B", prompt_ids=tuple(range(20, 120)), max_new_tokens=1, arrival_ms=0),
        ]
        result = drive_time(SlowRunner(clock), workload, capacity=256, max_num_seqs=2,
                            token_budget=4, chunked_prefill=True,
                            prefill_policy="round_robin_backfill",
                            clock=clock.clock, sleep=clock.sleep)
        first = result["rounds"][0]
        self.assertEqual(result["engine_policy"], "round_robin")
        self.assertTrue(result["prefill_backfill"])
        self.assertEqual(first["prefill_tokens"], 4)
        self.assertTrue(result["lengths_ok"])

    def test_admission_and_first_execution_are_separate_events(self):
        workload = [
            dict(name="A", prompt_ids=tuple(range(1, 13)), max_new_tokens=1, arrival_ms=0),
            dict(name="B", prompt_ids=tuple(range(20, 28)), max_new_tokens=1, arrival_ms=0),
        ]
        admit_clock = FakeClock()
        admit = drive_time(SlowRunner(admit_clock), workload, capacity=64, max_num_seqs=2,
                           token_budget=4, chunked_prefill=True,
                           prefill_policy="admit_first", clock=admit_clock.clock,
                           sleep=admit_clock.sleep)
        fifo_clock = FakeClock()
        fifo = drive_time(SlowRunner(fifo_clock), workload, capacity=64, max_num_seqs=2,
                          token_budget=4, chunked_prefill=True, prefill_policy="fifo",
                          clock=fifo_clock.clock, sleep=fifo_clock.sleep)
        b_admit = admit["requests"]["B"]
        b_fifo = fifo["requests"]["B"]
        self.assertEqual(b_admit["admit_ms"], 0)
        self.assertEqual(b_admit["admit_to_execute_rounds"], 3)
        self.assertEqual(b_admit["admit_to_execute_ms"], 300)
        self.assertGreater(b_fifo["queue_wait_ms"], 0)
        self.assertEqual(b_fifo["admit_to_execute_ms"], 0)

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
