import importlib.util
import unittest
AVAILABLE=importlib.util.find_spec("torch") is not None
if AVAILABLE:
 from benchmarks.prof_baseline import percentile
@unittest.skipUnless(AVAILABLE,"requires torch")
class ProfileTests(unittest.TestCase):
 def test_percentile_and_single_value(self):
  self.assertEqual(percentile([1,2,3],.5),2);self.assertEqual(percentile([4],.95),4);self.assertIsNone(percentile([], .5))
if __name__=="__main__":unittest.main()
