import argparse
import json
import numpy as np
import soundfile as sf
import torch
from nam.models import init_from_nam

def render(model_path, dry_path, wet_path):
    with open(model_path, encoding="utf-8") as f:
        config = json.load(f)
    if config["architecture"] not in ("WaveNet", "Linear", "LSTM", "Sequential"):
        raise ValueError("Unsupported container: extract a validated standalone model first")
    x, sr = sf.read(dry_path, dtype="float32")
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono input")
    if config.get("sample_rate") != sr:
        raise ValueError("Input rate must equal explicit model sample rate")
    model = init_from_nam(config).eval()
    with torch.inference_mode():
        y = model(torch.from_numpy(x), pad_start=True).detach().cpu().numpy()
    if y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("Invalid output length or samples")
    sf.write(wet_path, y, sr, subtype="FLOAT")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("dry")
    p.add_argument("wet")
    a = p.parse_args()
    render(a.model, a.dry, a.wet)
