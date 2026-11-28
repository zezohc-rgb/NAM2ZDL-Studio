"""Inspect user-provided ZDL files without modifying or distributing them."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np

def inspect(path, weights=None):
    b=Path(path).read_bytes()
    result={"size":len(b),"sha256":hashlib.sha256(b).hexdigest(),"header_hex":b[:64].hex(),"weight_matches":[]}
    if weights is not None:
        for dtype in ("<f2",">f2","<f4",">f4"):
            w=np.asarray(weights,dtype=dtype)
            for i in range(0,len(w)-15,16):
                needle=w[i:i+16].tobytes()
                if len(set(needle))<4: continue
                offset=b.find(needle)
                if offset>=0:
                    result["weight_matches"].append({"dtype":dtype,"weight_index":i,"offset":offset,"inferred_start":offset-i*w.itemsize})
    return result

def compare(a,b):
    a,b=Path(a).read_bytes(),Path(b).read_bytes()
    runs=[]
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            if runs and runs[-1][1]==i: runs[-1][1]=i+1
            else: runs.append([i,i+1])
    return {"same_size":len(a)==len(b),"different_bytes":sum(e-s for s,e in runs)+abs(len(a)-len(b)),"changed_ranges":runs,"sizes":[len(a),len(b)]}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("zdl")
    p.add_argument("--compare")
    p.add_argument("--nam")
    a=p.parse_args()
    weights=json.loads(Path(a.nam).read_text())["weights"] if a.nam else None
    result=inspect(a.zdl,weights)
    if a.compare: result["comparison"]=compare(a.zdl,a.compare)
    print(json.dumps(result,indent=2))
