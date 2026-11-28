import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from tools.prepare_pair import prepare

class PairTests(unittest.TestCase):
    def test_gain_and_rate(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            x = .2*np.sin(2*np.pi*997*np.arange(48000)/48000)
            sf.write(p/"x.wav", x, 48000, subtype="FLOAT")
            sf.write(p/"y.wav", x*.25, 48000, subtype="FLOAT")
            self.assertEqual(prepare(p/"x.wav", p/"y.wav", p/"out"),44100)
            a, sr = sf.read(p/"out/dry.wav")
            b, sr2 = sf.read(p/"out/wet.wav")
            self.assertEqual((sr,sr2),(44100,44100))
            np.testing.assert_allclose(b,a*.25,atol=1e-7)
            self.assertAlmostEqual(np.sqrt(np.mean(a[100:-100]**2)), .2/np.sqrt(2), places=4)
    def test_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            sf.write(p/"x.wav",np.zeros(100),48000)
            sf.write(p/"y.wav",np.zeros(101),48000)
            with self.assertRaises(ValueError):
                prepare(p/"x.wav",p/"y.wav",p/"out")

if __name__ == "__main__":
    unittest.main()
