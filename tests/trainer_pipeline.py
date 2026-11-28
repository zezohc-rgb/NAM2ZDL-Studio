import torch
import tempfile
import os
import json
from pathlib import Path
from nam.models import WaveNet, init_from_nam

torch.manual_seed(42)
torch.set_num_threads(2)
# A2Lite topology regression with synthetic weights.
cfg={"layers_configs":[{"input_size":1,"condition_size":1,"head":{"out_channels":1,"kernel_size":16,"bias":True},"channels":3,"kernel_sizes":[6]*14+[15,15]+[6]*7,"dilations":[1,3,7,17,41,101,239]*2+[1,13]+[1,3,7,17,41,101,239],"activation":{"name":"LeakyReLU","negative_slope":0.01}}],"head":None,"head_scale":0.02,"sample_rate":44100}
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tools.train_44100 import train

with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    cfg["sample_rate"]=48000
    teacher=WaveNet.init_from_config(cfg).eval()
    template=p/"template"
    template.mkdir()
    teacher.export(template)
    source=next(template.glob("*.nam"))
    x=torch.randn(96000)*.1
    with torch.no_grad():
        y=teacher(x,pad_start=True).numpy()
    sf.write(p/"dry.wav",resample_poly(x.numpy(),147,160),44100,subtype="FLOAT")
    sf.write(p/"wet.wav",resample_poly(y,147,160),44100,subtype="FLOAT")
    best=train(source,p/"dry.wav",p/"wet.wav",p/"output",steps=int(os.environ.get("NAM_STEPS","200")))
    assert np.isfinite(best)
    result=json.loads(next((p/"output").glob("*.nam")).read_text())
    assert result["sample_rate"]==44100
    assert len(result["weights"])==1871
    report=json.loads((p/"output"/"validation.json").read_text())
    assert report["best_validation_esr"]==best
    assert report["steps"]==int(os.environ.get("NAM_STEPS","200"))
    loaded=init_from_nam(result).eval()
    probe=torch.randn(48000)*.2
    with torch.no_grad():
        ref=resample_poly(teacher(probe,pad_start=True).numpy(),147,160)
        pred=loaded(torch.from_numpy(resample_poly(probe.numpy(),147,160)),pad_start=True).numpy()
    esr=float(np.mean((ref-pred)**2)/max(np.mean(ref**2),1e-15))
    assert np.isfinite(esr)
    print(json.dumps({"validation_esr":best,"independent_probe_esr":esr,"steps":report["steps"]}))
