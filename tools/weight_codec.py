"""Experimental numeric codec. Does not establish DSP tensor order."""
import numpy as np
COUNT=1871
START=417
END=1821

def decode(raw):
    if len(raw)!=COUNT*4: raise ValueError("Invalid block length")
    u=np.frombuffer(raw,dtype="<u4").copy()
    m=u[START:END]
    e=(m>>23)&255
    if np.any((e<=104)|(e>=255)): raise ValueError("Unsupported exponent")
    m[:]=m-np.uint32(104<<23)
    return u.view("<f4")

def encode(values):
    a=np.asarray(values,dtype="<f4")
    if a.shape!=(COUNT,) or not np.isfinite(a).all(): raise ValueError("Invalid weights")
    u=a.view("<u4").copy()
    m=u[START:END]
    e=(m>>23)&255
    if np.any((e==0)|(e>=151)): raise ValueError("Unsupported exponent")
    m[:]=m+np.uint32(104<<23)
    return u.tobytes()

def verify(raw):
    return encode(decode(raw))==raw
