"""Retrain a standalone 48 kHz NAM using a user-supplied excitation WAV."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from nam.models import init_from_nam
from tools.train_44100 import train

def _retrain(source, excitation, output, steps=5000, template=None):
    cfg=json.loads(Path(source).read_text())
    if cfg.get("sample_rate")!=48000:
        raise ValueError("Expected a 48 kHz source NAM")
    x,sr=sf.read(excitation,dtype="float32")
    if sr!=48000 or x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono 48 kHz excitation")
    model=init_from_nam(cfg).eval()
    with torch.no_grad():
        y=model(torch.from_numpy(x),pad_start=True).cpu().numpy()
    if y.shape!=x.shape or not np.isfinite(y).all():
        raise ValueError("Invalid teacher output")
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        sf.write(p/"dry.wav",resample_poly(x,147,160),44100,subtype="FLOAT")
        sf.write(p/"wet.wav",resample_poly(y,147,160),44100,subtype="FLOAT")
        return train(template or source,p/"dry.wav",p/"wet.wav",output,steps=steps)

def retrain(source, excitation, output, steps=5000, template=None, teacher_index=None):
    from tools.extract_nam import extract
    root=json.loads(Path(source).read_text())
    if root["architecture"]!="SlimmableContainer":
        return _retrain(source,excitation,output,steps,template)
    models=root["config"]["submodels"]
    def compatible(m):
        layers=m.get("config",{}).get("layers",[])
        return m.get("architecture")=="WaveNet" and len(layers)==1 and layers[0].get("channels")==3 and len(layers[0].get("dilations",[]))==23 and len(m.get("weights",[]))==1871
    candidates=[i for i,s in enumerate(models) if compatible(s["model"])]
    if not candidates and template is None:
        raise ValueError("No compatible A2Lite submodel; supply --template")
    if teacher_index is None:
        teacher_index=max(range(len(models)),key=lambda i:len(models[i]["model"]["weights"]))
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        extract(source,teacher_index,p/"teacher.nam")
        if template is None:
            extract(source,candidates[0],p/"student.nam")
            template=p/"student.nam"
        print("Teacher submodel:",teacher_index,"Student:",template,flush=True)
        return _retrain(p/"teacher.nam",excitation,output,steps,template)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("excitation")
    p.add_argument("output")
    p.add_argument("--template",help="Standalone A2Lite initialization NAM")
    p.add_argument("--steps",type=int,default=5000)
    p.add_argument("--teacher-index",type=int)
    a=p.parse_args()
    print("Best validation ESR:",retrain(a.source,a.excitation,a.output,a.steps,a.template,a.teacher_index))
