import glob
import json
import os

import yaml

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")) as f:
    config = yaml.safe_load(f)

OUT = config["map_out"]
MERGED = OUT.replace(".jsonl", "_all.jsonl")

records = {}
for path in sorted(glob.glob(OUT.replace(".jsonl", "_shard*.jsonl"))):
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            records[r["key"]] = r
    print(f"{path}: {sum(1 for _ in open(path))} records")

# Shards were strided, so restore the dataset's original question order.
with open(os.path.join(config["dataset"], "vstat_qa_clean.json")) as f:
    dataset = json.load(f)
order = [
    f"{q['video_path']}::{q['question']}"
    for task in dataset["data"].values()
    for q in task
]
merged = [records[k] for k in order if k in records]

with open(MERGED, "w") as f:
    for r in merged:
        f.write(json.dumps(r) + "\n")

print(f"\nwrote {len(merged)} records to {MERGED}")
