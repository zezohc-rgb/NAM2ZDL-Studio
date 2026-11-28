import json
import tempfile
from pathlib import Path
import torch
from nam.models import init_from_nam

torch.manual_seed(42)
torch.set_num_threads(2)
cfg={"version":"0.5.4","architecture":"Linear","config":{"receptive_field":1,"bias":False},"weights":[0.25],"sample_rate":44100}
model=init_from_nam(cfg)
x=torch.randn(4096)*0.1
target=x*0.75
opt=torch.optim.Adam(model.parameters(),lr=0.03)
def loss():
    return (model(x,pad_start=True)-target).square().mean()
initial=loss().item()
for i in range(100):
    opt.zero_grad()
    l=loss()
    l.backward()
    opt.step()
final=loss().item()
assert final<initial*0.01,(initial,final)
with tempfile.TemporaryDirectory() as d:
    model.eval()
    model.export(Path(d))
    files=list(Path(d).glob("*.nam"))
    assert len(files)==1,files
    out=json.loads(files[0].read_text())
    assert out["sample_rate"]==44100
    loaded=init_from_nam(out).eval()
    torch.testing.assert_close(model(x),loaded(x))
print({"initial_mse":initial,"final_mse":final,"sample_rate":44100})
