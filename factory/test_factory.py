import unittest
from factory import benchmark

class Review(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=str(i),a_usd=.1,b_usd=.01,a_ms=100,b_ms=130,passed=True,quality=4) for i in range(20)]
    def test_pass(self):
        self.assertTrue(benchmark(self.rows)['passed'])
    def test_incomplete(self):
        with self.assertRaises(ValueError):benchmark(self.rows[:19])
    def test_replay(self):
        with self.assertRaises(ValueError):benchmark(self.rows+[self.rows[0]])
    def test_failures(self):
        for key,value in [('quality',3),('b_usd',.07),('b_ms',350),('passed',False)]:
            self.assertFalse(benchmark([{**r,key:value} for r in self.rows])['passed'])
