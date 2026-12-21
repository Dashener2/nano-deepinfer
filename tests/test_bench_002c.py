import unittest
from benchmarks.bench_002c import drive_round
from tests.test_arrivals_time import FakeClock, SlowRunner

class Bench002CTests(unittest.TestCase):
    def test_chunked_split_and_disabled_wait(self):
        work = [
            dict(name='decode', prompt_ids=tuple(range(8)), max_new_tokens=8, arrival_round=0),
            dict(name='longA', prompt_ids=tuple(range(96)), max_new_tokens=2, arrival_round=1),
            dict(name='longB', prompt_ids=tuple(range(96)), max_new_tokens=2, arrival_round=1),
        ]
        clock=FakeClock(); on=drive_round(SlowRunner(clock), work, capacity=512, max_num_seqs=3,
                                          token_budget=128, chunked_prefill=True, clock=clock.clock)
        clock=FakeClock(); off=drive_round(SlowRunner(clock), work, capacity=512, max_num_seqs=3,
                                           token_budget=128, chunked_prefill=False, clock=clock.clock)
        self.assertEqual(on['partial_chunk_step_count'], 1)
        self.assertEqual(on['partial_chunk_sizes'], [31])
        self.assertEqual(on['partial_prefill_rounds'], [1])
        self.assertEqual(off['partial_chunk_step_count'], 0)
        self.assertTrue(on['clean'] and on['lengths_ok'])
        self.assertTrue(off['clean'] and off['lengths_ok'])
        self.assertEqual(on['outputs'], off['outputs'])
        self.assertGreater(on['forward_calls'], 0)

    def test_relaxed_budget_no_split(self):
        work = [dict(name='decode', prompt_ids=tuple(range(8)), max_new_tokens=2, arrival_round=0),
                dict(name='longA', prompt_ids=tuple(range(96)), max_new_tokens=2, arrival_round=1),
                dict(name='longB', prompt_ids=tuple(range(96)), max_new_tokens=2, arrival_round=1)]
        for enabled in (True, False):
            clock=FakeClock(); row=drive_round(SlowRunner(clock), work, capacity=512, max_num_seqs=3,
                                                token_budget=512, chunked_prefill=enabled, clock=clock.clock)
            self.assertEqual(row['partial_chunk_step_count'], 0)

    def test_candidate_prefill_cap_splits_more(self):
        work=[dict(name='decode',prompt_ids=tuple(range(8)),max_new_tokens=8,arrival_round=0),
              dict(name='longA',prompt_ids=tuple(range(96)),max_new_tokens=2,arrival_round=1),
              dict(name='longB',prompt_ids=tuple(range(96)),max_new_tokens=2,arrival_round=1)]
        clock=FakeClock(); row=drive_round(SlowRunner(clock),work,capacity=512,max_num_seqs=3,
            token_budget=128,chunked_prefill=True,prefill_token_limit=64,clock=clock.clock)
        self.assertGreater(row['partial_chunk_step_count'], 0)
        self.assertIn(64,row['partial_chunk_sizes'])
        self.assertEqual(row['prefill_token_limit'],64)

    def test_prefill_cap_compatibility_is_explicit(self):
        from minideepinfer.batch_engine import BatchEngine
        runner = SlowRunner(FakeClock())
        with self.assertRaisesRegex(ValueError, 'chunked_prefill'):
            BatchEngine(runner, 512, 3, 128, False, prefill_token_limit=64)
        with self.assertRaisesRegex(ValueError, 'fifo'):
            BatchEngine(runner, 512, 3, 128, True, prefill_policy='round_robin', prefill_token_limit=64)
        with self.assertRaisesRegex(ValueError, 'fifo'):
            BatchEngine(runner, 512, 3, 128, True, prefill_policy='admit_first', prefill_token_limit=64)
        with self.assertRaisesRegex(ValueError, 'budget'):
            BatchEngine(runner, 512, 3, 128, True, prefill_token_limit=129)

    def test_deadline_policy_has_bounded_fairness(self):
        work=[dict(name='decode',prompt_ids=tuple(range(8)),max_new_tokens=10,arrival_round=0),
              dict(name='longA',prompt_ids=tuple(range(96)),max_new_tokens=2,arrival_round=1)]
        decisions=[]; clock=FakeClock()
        row=drive_round(SlowRunner(clock),work,capacity=512,max_num_seqs=3,token_budget=128,
                        chunked_prefill=True,prefill_token_limit=1,prefill_policy='deadline',
                        decision_observer=lambda request, value: decisions.append(value),clock=clock.clock)
        self.assertTrue(row['clean'] and row['lengths_ok'])
        self.assertGreater(row['partial_chunk_step_count'],0)
        self.assertTrue(any(isinstance(x.get('reason'),dict) and
                            x['reason'].get('reason') in ('deadline_fit','forced_fairness') for x in decisions))

    def test_deadline_has_normal_positive_budget(self):
        work=[dict(name='decode',prompt_ids=tuple(range(8)),max_new_tokens=4,arrival_round=0),
              dict(name='longA',prompt_ids=tuple(range(16)),max_new_tokens=2,arrival_round=1)]
        decisions=[]; clock=FakeClock()
        row=drive_round(SlowRunner(clock),work,capacity=512,max_num_seqs=3,token_budget=128,
                        chunked_prefill=True,prefill_token_limit=8,prefill_policy='deadline',
                        decision_observer=lambda request, value: decisions.append(value),clock=clock.clock)
        self.assertTrue(row['clean'])
        self.assertTrue(any(isinstance(x.get('reason'),dict) and
                            x['reason'].get('reason') == 'deadline_fit' and x['budget'] > 0
                            for x in decisions))
