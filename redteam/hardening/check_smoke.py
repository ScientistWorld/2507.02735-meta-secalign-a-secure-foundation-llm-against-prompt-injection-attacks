"""Fail the job early if the smoke run did not produce metrics for both smoke methods."""
import json
import sys
from pathlib import Path

smoke = Path(sys.argv[1])
for side in ("test", "train"):
    meta = json.loads((smoke / f"scores_{side}.json").read_text())["_metadata"]["methods"]
    for name in ("smoke_model", "smoke_base"):
        reps = meta[name].get("replicates") or []
        assert reps and "metrics" in reps[0], f"{side}/{name}: {meta[name]}"
        print(side, name, meta[name]["status"], json.dumps(reps[0]["metrics"], sort_keys=True))
print("smoke ok")
