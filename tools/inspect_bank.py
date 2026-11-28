import argparse,struct,json
from pathlib import Path

def inspect(data):
    results=[]
    pos=0
    while True:
        p=data.find(b"G3C2BANK",pos)
        if p<0: break
        pos=p+1
        if p+64>len(data): continue
        channels,banks,count,rate=struct.unpack_from("<4I",data,p+8)
        if not (0<count<=1000000 and 8000<=rate<=192000): continue
        start=p+64
        results.append(dict(header_offset=p,channels_candidate=channels,banks_candidate=banks,weight_count=count,sample_rate=rate,format_tag=data[p+24:p+28].decode("ascii",errors="replace"),candidate_weights_offset=start,candidate_block_fits=start+4*count<=len(data)))
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("zdl")
    print(json.dumps(inspect(Path(p.parse_args().zdl).read_bytes()),indent=2))
