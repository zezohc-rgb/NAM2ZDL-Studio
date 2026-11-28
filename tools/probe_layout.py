"""Read-only candidate layout analysis; not a verified ZDL encoder."""
import argparse,json
from pathlib import Path
import numpy as np

def probe(path,offset,nam):
    cfg=json.loads(Path(nam).read_text())
    layer=cfg["config"]["layers"][0]
    c=layer["channels"]
    kernels=layer["kernel_sizes"]
    sizes=[c*c*k for k in kernels]
    prefix=c+len(kernels)*(c*c+3*c)
    middle=sum(sizes)
    suffix=len(cfg["weights"])-prefix-middle
    if (prefix,middle,suffix)!=(417,1404,50):
        raise ValueError("Unsupported candidate layout")
    raw=Path(path).read_bytes()[offset:offset+4*(prefix+middle+suffix)]
    if len(raw)!=7484: raise ValueError("Truncated candidate")
    u=np.frombuffer(raw,dtype="<u4")
    exp=(u>>23)&255
    v=u.view("<f4").astype(np.float64)
    v[prefix:prefix+middle]=np.ldexp(v[prefix:prefix+middle],-104)
    pos=prefix
    rows=[]
    for i,(k,n) in enumerate(zip(kernels,sizes)):
        a=v[pos:pos+n]
        rows.append(dict(layer=i,kernel=k,offset=offset+4*pos,count=n,rms=float(np.sqrt(np.mean(a*a)))))
        pos+=n
    return dict(hypothesis_only=True,regions=[prefix,middle,suffix],exponent_ranges=[ [int(a.min()),int(a.max())] for a in (exp[:prefix],exp[prefix:pos],exp[pos:])],finite=bool(np.isfinite(v).all()),candidate_layers=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("zdl")
    p.add_argument("offset",type=lambda s:int(s,0))
    p.add_argument("nam")
    a=p.parse_args()
    print(json.dumps(probe(a.zdl,a.offset,a.nam),indent=2))
