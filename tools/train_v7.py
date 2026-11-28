import argparse
import tempfile
import os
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
    floor=max(float(y[:split].square().mean())*0.01,1e-8)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=lr*0.05)
    starts=torch.arange(0,split-rf-block+2,block)
    energies=torch.stack([y[int(s)+rf-1:int(s)+rf+block-1].square().mean() for s in starts])
    order=torch.argsort(energies)
    groups=[g for g in torch.tensor_split(order,4) if len(g)]
    def balanced(j):
        g=groups[j%len(groups)]
        return int(starts[g[int(torch.randint(len(g),(1,),generator=rng))]])
    def loss_at(start,training=False):
        pred=model(x[start:start+rf+block-1],pad_start=False)
        target=y[start+rf-1:start+rf+block-1]
        loss=(pred-target).square().mean()/target.square().mean().clamp_min(floor)
        if training:
            for n in (128,256,512,1024,2048):
                a=torch.fft.rfft(pred.reshape(-1,n)*torch.hann_window(n))
                b=torch.fft.rfft(target.reshape(-1,n)*torch.hann_window(n))
                loss=loss+0.025*(a.abs()-b.abs()).square().mean()/b.abs().square().mean().clamp_min(floor*n)
            loss=loss+0.15*(torch.diff(pred)-torch.diff(target)).square().mean()/torch.diff(target).square().mean().clamp_min(floor*0.1)
        return loss
    def save_best():
        with tempfile.TemporaryDirectory(dir=output) as d:
            model.export(Path(d))
            files=list(Path(d).glob("*.nam"))
            if len(files)!=1:
                raise RuntimeError("Expected exactly one exported NAM")
            exported=json.loads(files[0].read_text())
            if exported["sample_rate"]!=44100 or len(exported["weights"])!=1871:
                raise RuntimeError("Invalid exported model")
            os.replace(files[0],output/"best.nam")
    model.eval()
    with torch.no_grad():
        best=float(torch.stack([loss_at(s) for s in range(split,len(x)-rf-block+2,rf+block)]).mean())
    print("baseline_validation_esr",best,flush=True)
    save_best()
    for i in range(steps):
        model.train()
        start=int(torch.randint(0,split-rf-block+2,(1,),generator=rng))
        opt.zero_grad()
        losses=[]
        for j in range(4):
            start=balanced(j)
            l=loss_at(start,training=True)
            (l/4).backward()
            losses.append(l.detach())
        loss=torch.stack(losses).mean()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        scheduler.step()
        if i%100==0 or i==steps-1:
            model.eval()
            with torch.no_grad():
                val=float(torch.stack([loss_at(s) for s in range(split,len(x)-rf-block+2,rf+block)]).mean())
            print(i,float(loss),val,flush=True)
            if np.isfinite(val) and val<best:
                best=val
                save_best()
    (output/"validation.json").write_text(json.dumps({"best_validation_esr":best,"steps":steps,"learning_rate":lr},allow_nan=False,indent=2))
    return best

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("template","dry","wet","output"):
        p.add_argument(name)
    p.add_argument("--steps",type=int,default=2000)
    a=p.parse_args()
    train(a.template,a.dry,a.wet,a.output,a.steps)
