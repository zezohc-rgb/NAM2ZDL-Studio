import unittest
import numpy as np
from weight_codec import encode,decode,verify

class CodecTests(unittest.TestCase):
    def test_roundtrip(self):
        rng=np.random.default_rng(42)
        v=rng.uniform(-1,1,1871).astype("<f4")
        raw=encode(v)
        self.assertEqual(len(raw),7484)
        self.assertTrue(verify(raw))
        np.testing.assert_array_equal(decode(raw),v)
    def test_truncated(self):
        with self.assertRaises(ValueError):
            decode(bytes(7480))
    def test_zero_middle_rejected(self):
        with self.assertRaises(ValueError):
            encode(np.zeros(1871,dtype="<f4"))
if __name__=="__main__":
    unittest.main()
