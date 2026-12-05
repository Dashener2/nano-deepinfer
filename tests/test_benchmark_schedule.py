"""Arrival-driven scheduling records without a model or device."""

import unittest

from minideepinfer.benchmark_schedule import compare_outputs, drive


class CountingRunner:
    def __init__(self):
        self.batches = []
        self.released = []

    def run_batch(self, steps):
        self.batches.append(tuple(steps))
        return tuple((sum(step.input_ids) + len(step.positions)) % 997
                     if step.is_last_prompt_chunk else None for step in steps)

    def release(self, request_id):
        self.released.append(request_id)


def workload():
    return [
        dict(name="X", prompt_ids=(1, 2, 3, 4), max_new_tokens=3, arrival=0),
        dict(name="Y", prompt_ids=(5, 6, 7, 8, 9, 10, 11, 12), max_new_tokens=3, arrival=1),
    ]


class ScheduleBenchmarkTests(unittest.TestCase):
    def test_arrival_mixes_decode_with_a_later_prefill_chunk(self):
        runner = CountingRunner()
        result = drive(runner, workload(), capacity=64, max_num_seqs=2,
                       token_budget=4, chunked_prefill=True)
        self.assertTrue(result["mixed_rounds"] > 0)
        phases = [{(step["request"], step["phase"]) for step in row["steps"]} for row in result["rounds"]]
        self.assertIn({("X", "decode"), ("Y", "prefill")}, phases)
        self.assertEqual(result["finish_reasons"], {"X": "length", "Y": "length"})
        self.assertEqual([len(ids) for ids in result["outputs"].values()], [3, 3])
        self.assertTrue(result["clean"])
        self.assertEqual(result["free_slots"], 64)
        self.assertEqual(sorted(runner.released), ["req-0", "req-1"])

    def test_late_request_has_nonzero_first_token_round(self):
        runner = CountingRunner()
        result = drive(runner, workload(), capacity=64, max_num_seqs=1,
                       token_budget=4, chunked_prefill=True)
        y = result["requests"]["Y"]
        self.assertGreater(y["first_token_round"], y["submit_round"])
        self.assertEqual(len(y["itl_ms"]), 2)
        self.assertTrue(all(value >= 0 for value in y["itl_ms"]))

    def test_output_comparison_reports_the_first_divergence(self):
        rows = compare_outputs([
            dict(token_budget=64, chunked_prefill=False, outputs={"X": [1, 2, 3], "Y": [4, 5]}),
            dict(token_budget=4, chunked_prefill=True, outputs={"X": [1, 9, 3], "Y": [4, 5]}),
        ])
        self.assertEqual(rows["X"][4], dict(prefix_match=1, first_divergence=1, exact=False, repeats=1))
        self.assertEqual(rows["Y"][4], dict(prefix_match=2, first_divergence=None, exact=True, repeats=1))

    def test_invalid_workload_and_budget_are_rejected(self):
        duplicate = workload() + [dict(name="X", prompt_ids=(1,), max_new_tokens=1, arrival=0)]
        with self.assertRaises(ValueError):
            drive(CountingRunner(), duplicate, capacity=64, max_num_seqs=1,
                  token_budget=4, chunked_prefill=True)
        with self.assertRaises(ValueError):
            drive(CountingRunner(), workload(), capacity=64, max_num_seqs=2,
                  token_budget=1, chunked_prefill=True)
        with self.assertRaises(ValueError):
            drive(CountingRunner(), [dict(name="Z", prompt_ids=(1,), max_new_tokens=1, arrival=-1)],
                  capacity=64, max_num_seqs=1, token_budget=4, chunked_prefill=True)


if __name__ == "__main__":
    unittest.main()
