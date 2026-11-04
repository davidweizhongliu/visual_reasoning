"""Freeze a separate exploratory FAVOR CM/NSM/SAD sample; keep the original sample intact."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from prepare_toc_favor import SEED, write_frozen

ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = ("CM", "NSM", "SAD")


def prepare(existing=False, per_category=50):
    folder = ROOT / "datasets/favor_bench"
    parent_path = folder / "sample.json"
    dataset_path = folder / "vstat_qa_clean.json"
    parent = json.loads(parent_path.read_text())
    questions = [q for rows in json.loads(dataset_path.read_text())["data"].values() for q in rows]
    excluded = set(parent["excluded_item_ids"])
    pools = {c: [i for i, q in enumerate(questions, 1)
                 if q["source_task"] == c and q["item_id"] not in excluded] for c in CATEGORIES}
    if existing:
        selected = [i for i in parent["indices"] if questions[i - 1]["source_task"] in CATEGORIES]
        method = "Category subset of the original frozen 200-question sample"
    else:
        if per_category < 1 or any(len(pool) < per_category for pool in pools.values()):
            raise ValueError(f"Cannot draw {per_category} per category; pool sizes: { {c: len(p) for c, p in pools.items()} }")
        rng = random.Random(SEED)
        selected = sorted(i for c in CATEGORIES for i in rng.sample(pools[c], per_category))
        method = f"Uniform random sampling without replacement within each category, {per_category} each"
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate sample indices")
    for i in selected:
        if not (folder / questions[i - 1]["video_path"]).is_file():
            raise ValueError(f"Missing video for question {i}")
    stem = f"sample_cm_nsm_sad{len(selected)}" + ("_existing" if existing else "")
    manifest = dict(
        categories=list(CATEGORIES), seed=SEED, sampling=method,
        selection_timing="Exploratory category selection after observing partial AS results and VideoIndex results; no question-level outcome filtering",
        repo_id=parent["repo_id"], revision=parent["revision"],
        parent_sample_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        dataset_sha256=hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        annotation_sha256=parent["annotation_sha256"],
        exclusion_policy=parent["exclusion_policy"], excluded_item_ids=parent["excluded_item_ids"],
        eligible_counts={c: len(p) for c, p in pools.items()},
        indices=selected, item_ids=[questions[i - 1]["item_id"] for i in selected],
        counts_by_dimension=dict(Counter(questions[i - 1]["source_task"] for i in selected)),
    )
    write_frozen(folder / (stem + ".json"), manifest)
    (folder / (stem + "_args.txt")).write_text(" ".join(f"--index {i}" for i in selected) + "\n")
    print(json.dumps({"sample": str(folder / (stem + ".json")),
                      "counts": manifest["counts_by_dimension"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", action="store_true", help="Restrict the original 200-question sample")
    parser.add_argument("--per-category", type=int, default=50)
    args = parser.parse_args()
    prepare(args.existing, args.per_category)
