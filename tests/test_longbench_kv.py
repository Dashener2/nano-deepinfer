import unittest
from benchmarks.longbench_kv import answers, edit_similarity, f1, normalize, middle_truncate, score

class LongBenchHelpers(unittest.TestCase):
    def test_answer_and_scores(self):
        self.assertEqual(answers("['a','b']"),['a','b'])
        self.assertEqual(normalize(' A  B '),'a b')
        self.assertEqual(score('passage_retrieval_en','Paragraph 15',['Paragraph 15']),1.0)
        self.assertGreater(f1('South West Ultras fan club.','South West Ultras fan club.'),.99)
        self.assertEqual(edit_similarity('abc','abc'),1.0)
        self.assertEqual(edit_similarity('abc','xyz'),0.0)
    def test_middle_truncate_preserves_edges(self):
        class Tok:
            def encode(self,s,add_special_tokens=False): return [ord(x) for x in s]
            def decode(self,ids,skip_special_tokens=True): return ''.join(map(chr,ids))
        text=''.join(chr(65+i) for i in range(20))
        value,meta=middle_truncate(Tok(),text,8)
        self.assertTrue(meta['truncated']);self.assertEqual(len(value),8);self.assertEqual(value[:4],text[:4]);self.assertEqual(value[-4:],text[-4:])
