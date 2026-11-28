import argparse
import json
import numpy as np
import soundfile as sf
from scipy.signal import welch

def compare(reference, candidate):
    x, sr = sf.read(reference, dtype="float64")
    y, sy = sf.read(candidate, dtype="float64")
    if sr != sy or x.shape != y.shape or x.ndim != 1 or len(x)<256:
        raise ValueError("Expected aligned mono signals of equal length and rate")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite audio")
    power = np.mean(x*x)
    if power < 1e-15:
        raise ValueError("Silent reference")
    eps = 1e-15
    esr = float(np.mean((x-y)**2)/power)
    f, px = welch(x, sr, nperseg=min(4096,len(x)))
    _, py = welch(y, sr, nperseg=min(4096,len(y)))
    mask = (f>=80)&(f<=min(12000,sr/2))&(px>max(px)*1e-6)
    delta = 10*np.log10((py+eps)/(px+eps))
    return {"sample_rate":sr,"esr":esr,"snr_db":float(-10*np.log10(max(esr,eps))),"gain_delta_db":float(10*np.log10(max(np.mean(y*y),eps)/power)),"spectral_rmse_db":float(np.sqrt(np.mean(delta[mask]**2))) if mask.any() else None}

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("candidate")
    a=p.parse_args()
    print(json.dumps(compare(a.reference,a.candidate),indent=2,allow_nan=False))
