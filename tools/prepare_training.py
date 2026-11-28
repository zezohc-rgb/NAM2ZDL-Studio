import argparse
import tempfile
from pathlib import Path
from tools.render_nam import render
from tools.prepare_pair import prepare
from tools.extract_nam import extract

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("dry",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--submodel",type=int,default=None)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        model=a.model
        if a.submodel is not None:
            model=tmp/"standalone.nam"
            extract(a.model,a.submodel,model)
        wet=tmp/"wet.wav"
        render(model,a.dry,wet)
        samples=prepare(a.dry,wet,a.output)
        print(f"Prepared {samples} samples at 44100 Hz")

if __name__=="__main__":
    main()
