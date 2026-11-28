import argparse
import json
import math
from pathlib import Path

def extract(source, index, destination):
    root = json.loads(Path(source).read_text(encoding="utf-8"))
    if root["architecture"] != "SlimmableContainer":
        raise ValueError("Expected SlimmableContainer")
    models = root["config"]["submodels"]
    if not 0 <= index < len(models):
        raise ValueError("Invalid submodel index")
    model = models[index]["model"]
    if model["architecture"] != "WaveNet":
        raise ValueError("Expected WaveNet")
    if not model.get("sample_rate"):
        model["sample_rate"] = root["sample_rate"]
    if model["sample_rate"] != root["sample_rate"]:
        raise ValueError("Conflicting sample rates")
    if not model["weights"] or not all(math.isfinite(w) for w in model["weights"]):
        raise ValueError("Invalid weights")
    with Path(destination).open("x", encoding="utf-8") as f:
        json.dump(model, f, allow_nan=False)
    return len(model["weights"])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("index", type=int)
    p.add_argument("destination")
    a = p.parse_args()
    print(extract(a.source, a.index, a.destination))
