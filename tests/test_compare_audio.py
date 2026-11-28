import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from tools.compare_audio import compare

class MetricsTests(unittest.TestCase):
    def test_identity_and_gain(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            x=.2*np.sin(2*np.pi*997*np.arange(44100)/44100)
            sf.write(p/"ref.wav",x,44100,subtype="FLOAT")
            sf.write(p/"same.wav",x,44100,subtype="FLOAT")
            sf.write(p/"half.wav",x*.5,44100,subtype="FLOAT")
            self.assertEqual(compare(p/"ref.wav",p/"same.wav")["esr"],0)
            m=compare(p/"ref.wav",p/"half.wav")
            self.assertAlmostEqual(m["esr"],.25,places=6)
            self.assertAlmostEqual(m["gain_delta_db"],-6.0206,places=4)
            self.assertAlmostEqual(m["snr_db"],6.0206,places=4)
