import argparse
import json
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from nam.models import init_from_nam

def train(template,dry,wet,output,steps=2000,lr=0.0003):
    with open(template,encoding="utf-8") as f:
        cfg=json.load(f)
    layers=cfg["config"]["layers"]
    if cfg["architecture"]!="WaveNet" or len(layers)!=1 or layers[0]["channels"]!=3 or len(layers[0]["dilations"])!=23:
        raise ValueError("Expected standalone 23-layer 3-channel WaveNet")
    if len(cfg["weights"]) != 1871:
        raise ValueError("Expected 1871 weights")
    if steps < 1:
        raise ValueError("Expected positive training steps")
    cfg["sample_rate"]=44100
    model=init_from_nam(cfg)
    x,sr=sf.read(dry,dtype="float32")
    y,sy=sf.read(wet,dtype="float32")
    if sr!=44100 or sy!=sr or x.shape!=y.shape or x.ndim!=1:
        raise ValueError("Expected aligned 44.1 kHz mono pair")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite audio")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    x,y=torch.from_numpy(x),torch.from_numpy(y)
    rf=model.receptive_field
    block=4096
    split=int(len(x)*.8)
    if split<rf+block or len(x)-split<rf+block:
        raise ValueError("Training and validation segments too short")
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    rng=torch.Generator().manual_seed(42)
    def loss_at(start):
        pred=model(x[start:start+rf+block-1],pad_start=False)
        target=y[start+rf-1:start+rf+block-1]
        return (pred-target).square().mean()/target.square().mean().clamp_min(1e-8)
    model.eval()
    with torch.no_grad():
        best=float(torch.stack([loss_at(s) for s in range(split,len(x)-rf-block+2,rf+block)]).mean())
    print("baseline_validation_esr",best,flush=True)
    model.export(output)
    for i in range(steps):
        model.train()
        start=int(torch.randint(0,split-rf-block+2,(1,),generator=rng))
        opt.zero_grad()
        loss=loss_at(start)
        loss.backward()
        opt.step()
        if i%100==0 or i==steps-1:
            model.eval()
            with torch.no_grad():
                val=float(torch.stack([loss_at(s) for s in range(split,len(x)-rf-block+2,rf+block)]).mean())
            print(i,float(loss),val,flush=True)
            if np.isfinite(val) and val<best:
                best=val
                model.export(output)
    return best

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("template","dry","wet","output"):
        p.add_argument(name)
    p.add_argument("--steps",type=int,default=2000)
    a=p.parse_args()
    train(a.template,a.dry,a.wet,a.output,a.steps)
