"""Candidate layout only; DSP compatibility not established."""
import itertools
import numpy as np

def indices(kernels, axes=(0,1,2), reverse=False, grouped=False):
    if len(kernels)!=23 or sorted(kernels)!=[6]*21+[15]*2:
        raise ValueError("Unsupported architecture")
    p=3
    prefix=[np.arange(3)]
    middle=[]
    groups=[]
    for k in kernels:
        a=np.arange(p,p+9*k).reshape(3,3,k)
        p+=9*k
        if reverse: a=a[:,:,::-1]
        middle.append(a.transpose(axes).ravel())
        g=[np.arange(p,p+3),np.arange(p+3,p+6),np.arange(p+6,p+15),np.arange(p+15,p+18)]
        groups.append(g)
        p+=18
    prefix.extend([g[j] for j in range(4) for g in groups] if grouped else [v for g in groups for v in g])
    order=np.concatenate(prefix+middle+[np.arange(p,p+50)])
    if len(order)!=1871 or not np.array_equal(np.sort(order),np.arange(1871)):
        raise ValueError("Invalid permutation")
    return order

def pack(weights,kernels,**kwargs):
    return np.asarray(weights)[indices(kernels,**kwargs)]

def unpack(weights,kernels,**kwargs):
    return np.asarray(weights)[np.argsort(indices(kernels,**kwargs))]

if __name__=="__main__":
    w=np.arange(1871)
    k=[6]*14+[15]*2+[6]*7
    for axes,reverse,grouped in itertools.product(itertools.permutations(range(3)),(False,True),(False,True)):
        opts=dict(axes=axes,reverse=reverse,grouped=grouped)
        assert np.array_equal(unpack(pack(w,k,**opts),k,**opts),w)
    print("24 candidate permutations roundtrip")
