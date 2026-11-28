"""Read-only comparison of candidate neural banks."""
import argparse,struct,zlib,hashlib,json
from pathlib import Path
def inspect(path):
    b=Path(path).read_bytes()
    p=b.find(b"G3C2BANK")
    if p<0 or p+64>len(b): raise ValueError("Bank header missing")
    channels,banks,count,rate=struct.unpack_from("<4I",b,p+8)
    if not 0<count<=1000000 or p+64+count*4>len(b): raise ValueError("Invalid count")
    w=b[p+64:p+64+count*4]
    return dict(file=Path(path).name,offset=p,count=count,rate=rate,tag=b[p+24:p+28].hex(),identifier=hex(struct.unpack_from("<I",b,p+28)[0]),candidate_scale=struct.unpack_from("<f",b,p+44)[0],crc32=hex(zlib.crc32(w)),adler32=hex(zlib.adler32(w)),sha256=hashlib.sha256(w).hexdigest()),w
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("first")
    p.add_argument("second")
    a=p.parse_args()
    x,w=inspect(a.first)
    y,v=inspect(a.second)
    print(json.dumps(dict(first=x,second=y,identical_weights=w==v),indent=2))
