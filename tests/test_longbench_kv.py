import unittest
from pathlib import Path

from benchmarks.longbench_kv import evidence, middle, official, samples


class LongBenchTests(unittest.TestCase):
    def test_middle(self):
        self.assertEqual(middle(list(range(10)), 4), [0, 1, 8, 9])
        self.assertEqual(middle([0, 1], 4), [0, 1])
        with self.assertRaises(ValueError):
            middle([0, 1], 0)

    def test_evidence(self):
        text = '段落1：abc\n段落2：def\n段落3：ghi'
        row = dict(context=text, answers=['段落2'], dataset='passage_retrieval_zh')
        offsets = [(i,i+1) for i in range(len(text))]
        self.assertEqual(evidence(row,text,offsets,8),'paragraph_removed')
        self.assertEqual(evidence(row,text,offsets,20),'paragraph_partial')

    @unittest.skipUnless(Path('/outputs/inputs/official.zip').exists(), 'requires LongBench inputs')
    def test_official(self):
        functions, _, limits = official(Path('/outputs/inputs'))
        self.assertEqual(functions['passage_retrieval_en']('15, 1', 'Paragraph 1'), .5)
        self.assertEqual(functions['passage_retrieval_zh']('段落10', '段落1'), 0)
        self.assertEqual(functions['multifieldqa_en']('The cat!', 'cat'), 1)
        self.assertAlmostEqual(functions['multifieldqa_zh']('北京，上海。','北京'), 2/3)
        self.assertEqual(functions['lcc']('```\n// comment\nabc\nxyz','abc'), 1)
        self.assertEqual(functions['lcc']('ab','abc'), .8)
        self.assertEqual(limits['passage_retrieval_zh'],32)
        self.assertEqual(limits['multifieldqa_zh'],64)
        rows = list(samples(Path('/outputs/inputs'), functions, 20))
        self.assertEqual(len({(x['dataset'],x['_id']) for x in rows}),100)
