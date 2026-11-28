import torch
import tempfile
import json
from pathlib import Path
from nam.models import WaveNet, init_from_nam

torch.manual_seed(42)
torch.set_num_threads(2)
# A2Lite topology regression with synthetic weights.
cfg={"layers_configs":[{"input_size":1,"condition_size":1,"head":{"out_channels":1,"kernel_size":16,"bias":True},"channels":3,"kernel_sizes":[6]*14+[15,15]+[6]*7,"dilations":[1,3,7,17,41,101,239]*2+[1,13]+[1,3,7,17,41,101,239],"activation":{"type":"LeakyReLU","negative_slope":0.01}}],"head":None,"head_scale":0.02,"sample_rate":44100}
model=WaveNet.init_from_config(cfg)
x=torch.randn(8192)*.1
with torch.no_grad():
    target=model(x,pad_start=True).detach()*.8
opt=torch.optim.Adam(model.parameters(),lr=.001)
def loss():
    return (model(x,pad_start=True)-target).square().mean()
initial=loss().item()
for i in range(30):
    opt.zero_grad()
    l=loss()
    l.backward()
    opt.step()
final=loss().item()
assert final<initial,(initial,final)
with tempfile.TemporaryDirectory() as d:
    model.eval()
    model.export(Path(d))
    files=list(Path(d).glob("*.nam"))
    assert len(files)==1
    cfg=json.loads(files[0].read_text())
    assert cfg["sample_rate"]==44100
    assert len(cfg["weights"])==1871, len(cfg["weights"])
    loaded=init_from_nam(cfg).eval()
    torch.testing.assert_close(model(x),loaded(x))
print({"initial_mse":initial,"final_mse":final,"weights":len(cfg["weights"])})
