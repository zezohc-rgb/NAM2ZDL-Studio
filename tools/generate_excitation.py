"""Experimental excitation, not a validated replacement for Tone3000."""
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, chirp

def generate(path, seed=42, validation=False):
    sr=48000
    rng=np.random.default_rng(seed)
    parts=[np.zeros(sr)]
    def add(x, peak):
        x=np.asarray(x,dtype=np.float64)
        n=min(480,len(x)//2)
        x[:n]*=np.linspace(0,1,n)
        x[-n:]*=np.linspace(1,0,n)
        parts.extend([x*peak/max(np.max(np.abs(x)),1e-12),np.zeros(sr//4)])
    t=np.arange(sr*4)/sr
    for level in [0.015,0.06,0.2,0.5,0.85]:
        add(chirp(t,35,t[-1],18000,method="logarithmic"),level)
        noise=sosfilt(butter(2,[65,6500],fs=sr,btype="bandpass",output="sos"),rng.normal(size=len(t)))
        add(noise,level)
        for _ in range(8):
            f=float(rng.choice([82.41,110,146.83,196,246.94,329.63]))*rng.uniform(0.94,1.06)
            u=np.arange(sr//2)/sr
            x=sum(np.sin(2*np.pi*f*k*u+rng.uniform(0,6.28))/k**1.3 for k in range(1,13))
            x*=np.exp(-u*rng.uniform(3,12))
            add(x,level*rng.uniform(.5,1))
        freqs=rng.uniform(70,2500,12)
        add(sum(np.sin(2*np.pi*f*t+rng.uniform(0,6.28)) for f in freqs),level)
    sf.write(path,np.concatenate(parts).astype(np.float32),sr,subtype="FLOAT")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    generate(a.output,a.seed)
