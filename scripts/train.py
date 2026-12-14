import argparse
import json
from pathlib import Path

import yaml

from reviewinsights.experiment import run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--out", default="results")
ap.add_argument("--artifacts", default="artifacts")
a = ap.parse_args()
s = run(yaml.safe_load(open(a.config)), Path(a.out), Path(a.artifacts))
print(json.dumps({k: v for k, v in s.items() if k != "results"}, indent=2))
