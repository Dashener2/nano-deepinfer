import json
import unittest

from benchmarks.prof_precision_report import ROOT, verify


class PrecisionAuditTests(unittest.TestCase):
    def test_invalid_evidence(self):
        path = ROOT / 'formal-float16-decode.json'
        for key in ('cache_dtype', 'timestamp', 'output', 'source'):
            with self.subTest(key=key):
                data = json.loads(path.read_text())
                row = data['trials'][1]
                if key == 'cache_dtype':
                    row[key] = 'torch.float32'
                elif key == 'timestamp':
                    row['rounds'][-1]['delivery_ns'] += 1000000
                elif key == 'output':
                    row['output_ids'][0][0] += 1
                else:
                    data['environment']['source_sha256']['benchmarks/prof_baseline.py'] = '0'*64
                with self.assertRaises(ValueError):
                    verify(data, 'float16', 'formal')

    def test_archived_series(self):
        for dtype in ('float32', 'bfloat16', 'float16'):
            verify(json.loads((ROOT / f'formal-{dtype}-decode.json').read_text()), dtype, 'formal')
