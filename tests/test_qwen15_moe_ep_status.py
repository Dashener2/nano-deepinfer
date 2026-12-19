import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from minideepinfer import verify_qwen15_moe_ep as ep
from minideepinfer.verify_qwen15_moe_ep import status_from_result


class Qwen15EpStatusTests(unittest.TestCase):
    def test_three_state_statuses(self):
        self.assertEqual(status_from_result({'passed': True, 'skipped': False}), 'PASS')
        self.assertEqual(status_from_result({'passed': False, 'skipped': False}), 'FAIL')
        self.assertEqual(status_from_result({'passed': False, 'skipped': True}), 'SKIPPED')
        self.assertEqual(status_from_result({'passed': True, 'skipped': True}), 'SKIPPED')

    def setUp(self):
        self.worker = dict(execution_passed=True, exitcodes=[0, 0], ranks=[])
        self.watch = dict(timeout_detected=True, exitcodes=[-15, -15])
        for rank, times in enumerate(((10, 12), (4, 10))):
            rounds = [dict(plans=[dict(phase='decode', input_len=1)], elapsed_ms=t,
                           outputs=[dict(request_id='0', token_id=1)]) for t in times]
            case = dict(rounds=rounds, round_count=2, all_match=True, status='PASS',
                        requests=[dict(actual_ids=[1, 1])], seconds=1, capacity=2, free_slots=2,
                        live_prefixes=0, peak_allocated=1, active_rounds=2, sync_empty_rounds=0,
                        stats=dict(layer_calls=2, expert_calls={'1': 2}, sends=[1, 1],
                                   receives=[1, 1], payload_bytes=8, metadata_bytes=4))
            self.worker['ranks'].append(dict(rank=rank, cases={'x': case}, device=rank,
                model=dict(num_experts_per_tok=1, num_hidden_layers=1), model_info=dict(weight_bytes=1),
                load_seconds=1, peak_allocated=1, current_allocated=1,
                layer_case=dict(passed=True), fixed_prefix=dict(passed=True)))

    def check_cli(self, status='FAIL', benchmark=False):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ep, 'active_cases', return_value=[dict(name='x')]), \
             patch.object(ep, 'launch', side_effect=[self.worker, self.watch]), patch.object(ep, 'evidence', return_value={}), \
             patch.object(ep, 'sha256_file', return_value='hash'), patch.dict(ep.os.environ, {}, clear=True), patch('builtins.print'):
            path = Path(tmp) / 'report.json'
            code = ep.main(['ep', '--model', tmp, '--reference-file', 'ref', '--output', str(path)]
                           + (['--benchmark'] if benchmark else []))
            data = json.loads(path.read_text())
            self.assertEqual((code, data['status'], data['passed'], data['command_ok']),
                             (int(status == 'FAIL'), status, status == 'PASS', status != 'FAIL'))
            return data

    def test_delivery(self):
        case = self.check_cli('PASS')['cases']['x']
        self.assertEqual((case['ttft_p50'], case['itl_p50'], case['itl_p95']), (7, 4, 5.8))

    def test_rank1_layer(self):
        self.worker['ranks'][1]['layer_case']['passed'] = False
        self.check_cli()

    def test_rank1_prefix(self):
        self.worker['ranks'][1]['fixed_prefix']['passed'] = False
        self.check_cli()

    def test_mixed(self):
        self.worker['ranks'][1]['fixed_prefix'] = dict(skipped=True, passed=False)
        self.check_cli(benchmark=True)

    def test_skipped(self):
        for rank in self.worker['ranks']:
            rank['fixed_prefix'] = rank['layer_case'] = dict(skipped=True, passed=False)
        self.check_cli('PASS_WITH_SKIPPED', True)
        self.check_cli()

    def test_missing(self):
        self.worker['ranks'].pop()
        self.check_cli()

    def test_duplicate(self):
        self.worker['ranks'].append(self.worker['ranks'][1])
        self.check_cli()

    def test_worker(self):
        self.worker = RuntimeError('worker died')
        self.check_cli()

    def test_exit(self):
        self.worker['exitcodes'][1] = 1
        self.check_cli()

    def test_execution(self):
        self.worker['execution_passed'] = False
        self.check_cli()

    def test_cleanup(self):
        self.watch['exitcodes'][1] = None
        self.check_cli()

    def test_timeout(self):
        self.watch = TimeoutError('cleanup')
        self.check_cli()
