import copy,json
import numpy as np
import torch
import torch.nn.functional as F
from nam.models import init_from_nam

def render(m,x):
    a=m["config"]["layers"][0]; c=a["channels"]
    w=torch.tensor(m["weights"],dtype=torch.float32); p=0
    def take(*s):
        nonlocal p
        n=int(np.prod(s)); t=w[p:p+n].reshape(s); p+=n; return t
    x=torch.tensor(x).reshape(1,1,-1)
    z=F.conv1d(x,take(c,1,1)); h=torch.zeros_like(z)
    for k,d,act in zip(a["kernel_sizes"],a["dilations"],a["activation"]):
        kernel=take(c,c,k); bias=take(c)
        v=F.conv1d(F.pad(z,((k-1)*d,0)),kernel,bias,dilation=d)
        v=F.leaky_relu(v+F.conv1d(x,take(c,1,1)),act["negative_slope"])
        h=h+v; z=z+F.conv1d(v,take(c,c,1),take(c))
    k=a["head"]["kernel_size"]
    y=F.conv1d(F.pad(h,(k-1,0)),take(1,c,k),take(1))*take(1)
    assert p==len(w)
    return y.flatten().detach().numpy()

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("model"); args=p.parse_args()
    m=json.load(open(args.model)); rng=np.random.default_rng(44100)
    torch.set_num_threads(2)
    a=m["config"]["layers"][0]
    rf=1+sum((k-1)*d for k,d in zip(a["kernel_sizes"],a["dilations"]))+a["head"]["kernel_size"]-1
    x=rng.normal(0,.2,rf+8192).astype("float32")
    for name in ("original","synthetic"):
        q=copy.deepcopy(m)
        if name=="synthetic":
            q["weights"]=rng.normal(0,.08,len(m["weights"])).astype("float32").tolist()
            q["weights"][-1]=q["config"]["head_scale"]
        with torch.inference_mode():
            y=init_from_nam(q).eval()(torch.from_numpy(x),pad_start=True).detach().numpy()
            z=render(q,x)
        y=y[rf:]; z=z[rf:]
        esr=float(np.sum((y-z)**2)/max(np.sum(y*y),1e-20))
        print(name,"rf",rf,"esr",esr,"max_abs",float(np.max(np.abs(y-z))),flush=True)
        if not np.isfinite(esr) or esr>1e-8: raise RuntimeError("Renderer not validated")
