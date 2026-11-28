"""Convert an aligned mono dry/wet pair without independent normalization."""
import argparse
from pathlib import Path
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, firwin

def prepare(dry, wet, output, target=44100):
    x, sx = sf.read(dry, dtype="float64")
    y, sy = sf.read(wet, dtype="float64")
    if sx != sy or x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("Expected aligned mono files with equal lengths and sample rates")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite audio")
    g = gcd(sx, target)
    up, down = target // g, sx // g
    if up != down:
        m = max(up, down)
        h = firwin(64*m+1, 1/m, window=("kaiser", 12.0))
        x, y = (resample_poly(z, up, down, window=h) for z in (x,y))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, z in (("dry", x), ("wet", y)):
        sf.write(output / (name + ".wav"), z, target, subtype="FLOAT")
    return len(x)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dry")
    p.add_argument("wet")
    p.add_argument("output")
    a = p.parse_args()
    print(prepare(a.dry, a.wet, a.output))
