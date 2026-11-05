"""Convert pinned TOC/FAVOR releases and freeze random samples without reading results.

The full releases live under datasets/{toc_bench,favor_bench}/hf. Run with
--download on a new machine, or without it to convert files already downloaded.
--sample prints the frozen --index arguments for either evaluation launcher.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261104
SOURCES = {
    "toc": ("toc_bench", "anonymous-video-benchmark/toc_bench",
            "da3065053d958c38151304e33a42e138b1899eaf",
            ["README.md", "answer_final.json", "data/*", "videos/*"]),
    "favor": ("favor_bench", "FAVOR-Bench/FAVOR",
              "bd4633d4ea8a5c6332f34a9eadfc5ee769309690",
              ["README.md", "question_perspective.json", "video_perspective.json", "videos/FAVOR-Bench/*"]),
}
TOC_DIMS = (
    "event_existence", "event_count", "reappear_identity", "reappear_or_disappear",
    "cross_object_order", "event_ordering", "temporal_location", "duration_category",
    "conditional_state", "relative_spatial_change",
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_frozen(path, value):
    """Never silently replace a sample or dataset already used by an evaluation."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing {path} differs; use a separate dataset folder for a new protocol")
        return
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def convert_toc(rows):
    converted = []
    for row in rows:
        dim = row["metadata"]["dim"]
        if dim not in TOC_DIMS:
            raise ValueError(f"Unknown diagnostic dimension: {dim}")
        q = dict(item_id=row["qa_id"], video_id=row["video_id"],
                 video_path="hf/" + row["video_path"], video_source="TOC-Bench",
                 source_task=dim, question=row["question"], source_format=row["format"])
        fmt = row["format"]
        if fmt in ("mcq_4", "sp"):
            labels = "ABCD" if fmt == "mcq_4" else "AB"
            prefix = "option_" if fmt == "mcq_4" else "statement_"
            choices = [row[prefix + label] for label in labels]
            answer = row["correct_answer"]
            if answer not in labels:
                raise ValueError(f"Invalid option label for {row['qa_id']}")
            q.update(answer_type="mcq", answer=answer, choices=choices, answer_index=labels.index(answer))
            q["question"] += "\n\n" + "\n".join(f"({label}) {text}" for label, text in zip(labels, choices))
        elif fmt == "numerical":
            allowed = row["allowed_answers"]
            if row["correct_answer"] not in allowed:
                raise ValueError("Count answer not among the published allowed answers")
            q.update(answer_type="count_bucket", answer=row["correct_answer"], allowed_answers=allowed)
            q["question"] += "\n\nAllowed answers: " + ", ".join(allowed) + "."
        elif fmt in ("ordering_3", "ordering_4"):
            events = row["events"]
            labels = [event["label"] for event in events]
            if sorted(row["correct_order"]) != sorted(labels) or len(set(labels)) != len(labels):
                # Preserve the published annotation, but do not sample an unscorable item.
                q["annotation_issue"] = "correct_order is not a permutation of all published event labels"
            q.update(answer_type="ordering", answer=",".join(row["correct_order"]))
            q["question"] += "\n\n" + "\n".join(f"{e['label']}: {e['event_text']}" for e in events)
        else:
            raise ValueError(f"Unknown TOC format: {fmt}")
        converted.append(q)
    return converted


def convert_favor(rows):
    converted = []
    for row in rows:
        choices = row["options"]
        if choices.count(row["correct_answer"]) != 1 or not 2 <= len(choices) <= 26:
            raise ValueError(f"Ambiguous option mapping: {row['question_key']}")
        answer_index = choices.index(row["correct_answer"])
        converted.append(dict(
            item_id=row["question_key"], video_id=Path(row["video_name"]).stem,
            video_path="hf/videos/FAVOR-Bench/" + row["video_name"], video_source="FAVOR-Bench",
            source_task=row["task_type"], answer_type="mcq", choices=choices,
            answer=chr(65 + answer_index), answer_index=answer_index,
            question=row["question"] + "\n\n" + "\n".join(
                f"({chr(65 + i)}) {choice}" for i, choice in enumerate(choices))))
    return converted


def video_alias(path):
    """Match source filenames across Video-Index's repackaging and source prefixes."""
    name = Path(path).name
    return name.removeprefix("charades_").removeprefix("perception_test_")


def prior_video_names():
    names = set()
    inputs = {}
    vidx = ROOT / "datasets/video_index_v1_1/items/test.jsonl"
    train = ROOT / "datasets/fable_test_data/vstat_qa_clean.json"
    # Require both files rather than silently changing eligibility on another machine.
    for path in (vidx, train):
        if not path.exists():
            raise ValueError(f"Overlap metadata missing: {path}")
        inputs[str(path.relative_to(ROOT))] = sha256(path)
    for row in map(json.loads, vidx.read_text().splitlines()):
        names.add(video_alias(row["source_video"].split("::")[-1]))
    for rows in json.loads(train.read_text())["data"].values():
        for row in rows:
            names.add(video_alias(row["video_path"]))
    return names, inputs


def frozen_sample(benchmark, rows, annotation):
    """The sample frozen on the machine that first prepared it (scripts/evaluation/frozen_samples/), so another
    machine reproduces it exactly without the overlap datasets (Video-Index items, train-77) that defined its
    exclusions. Holds only ids, indices and hashes; refused unless the annotations and ids match."""
    path = ROOT / "scripts/evaluation/frozen_samples" / f"{SOURCES[benchmark][0]}.json"
    if not path.exists():
        return None
    sample = json.loads(path.read_text())
    if sample["annotation_sha256"] != sha256(annotation):
        raise ValueError(f"{path} was frozen from different annotations")
    if [rows[i - 1]["item_id"] for i in sample["indices"]] != sample["item_ids"]:
        raise ValueError(f"{path} indices do not select its recorded questions")
    return sample


def select_sample(benchmark, rows, excluded_names, seed=SEED):
    eligible, excluded = [], []
    for index, q in enumerate(rows, 1):
        (excluded if q.get("annotation_issue") or video_alias(q["video_path"]) in excluded_names else eligible).append(index)
    rng = random.Random(seed)
    if benchmark == "toc":
        groups = defaultdict(list)
        for index in eligible:
            groups[rows[index - 1]["source_task"]].append(index)
        selected = []
        for dim in TOC_DIMS:
            if len(groups[dim]) < 10:
                raise ValueError(f"Only {len(groups[dim])} eligible questions in {dim}")
            selected.extend(rng.sample(groups[dim], 10))
    else:
        selected = rng.sample(eligible, 200)
    return sorted(selected), excluded


def prepare(benchmark, verify=True):
    folder, repo_id, revision, _ = SOURCES[benchmark]
    out = ROOT / "datasets" / folder
    annotation = out / "hf" / ("data/test.jsonl" if benchmark == "toc" else "question_perspective.json")
    raw = ([json.loads(line) for line in annotation.read_text().splitlines()]
           if benchmark == "toc" else json.loads(annotation.read_text()))
    rows = convert_toc(raw) if benchmark == "toc" else convert_favor(raw)
    # Stable grouping and within-group ordering define the evaluator's one-based indices.
    groups = defaultdict(list)
    for q in rows:
        groups[q["source_task"]].append(q)
    data = {task: sorted(groups[task], key=lambda q: q["item_id"])
            for task in (TOC_DIMS if benchmark == "toc" else sorted(groups))}
    rows = [q for group in data.values() for q in group]
    assert len({q['item_id'] for q in rows}) == len(rows)
    assert len({(q['video_path'], q['question']) for q in rows}) == len(rows), "Evaluator key collision"
    for q in rows:
        path = (out / q["video_path"]).resolve()
        if not path.is_relative_to(out.resolve()):
            raise ValueError("Video path escapes dataset directory")
        if verify and (not path.is_file() or path.stat().st_size == 0):
            raise ValueError(f"Video missing or empty: {path}")
    dataset = dict(dataset_name="TOC-Bench" if benchmark == "toc" else "FAVOR-Bench",
                   version=revision, video_root=".", data=data)
    sample = frozen_sample(benchmark, rows, annotation)
    if sample is not None:
        indices = sample["indices"]
    else:
        excluded_names, overlap_inputs = prior_video_names()
        indices, excluded = select_sample(benchmark, rows, excluded_names)
        sample = dict(seed=SEED, repo_id=repo_id, revision=revision,
                      annotation_sha256=sha256(annotation),
                      sampling="10 per diagnostic dimension" if benchmark == "toc" else "uniform 200 questions",
                      exclusion_policy="Exclude source video filenames present in Video-Index v1.1 or train-77 (normalize Charades and Perception Test prefixes), and structurally invalid event-order annotations. No result-based filtering.",
                      overlap_metadata_sha256=overlap_inputs,
                      excluded_item_ids=[rows[i-1]["item_id"] for i in excluded],
                      annotation_issues={q["item_id"]: q["annotation_issue"] for q in rows if q.get("annotation_issue")},
                      total_questions=len(rows), eligible_questions=len(rows)-len(excluded),
                      indices=indices, item_ids=[rows[i-1]["item_id"] for i in indices],
                      counts_by_dimension=dict(sorted(Counter(rows[i-1]["source_task"] for i in indices).items())),
                      counts_by_answer_type=dict(sorted(Counter(rows[i-1]["answer_type"] for i in indices).items())))
    write_frozen(out / "vstat_qa_clean.json", dataset)
    write_frozen(out / "sample.json", sample)
    (out / "sample_args.txt").write_text(" ".join(f"--index {i}" for i in indices) + "\n")
    print(json.dumps({"benchmark": benchmark, "questions": len(rows), "sample": len(indices),
                      "excluded_questions": len(sample["excluded_item_ids"]), "sample_counts": sample["counts_by_dimension"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=SOURCES)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--annotations-only", action="store_true", help="freeze selection while videos download")
    args = parser.parse_args()
    folder, repo_id, revision, includes = SOURCES[args.benchmark]
    out = ROOT / "datasets" / folder
    if args.sample:
        sample = json.loads((out / "sample.json").read_text())
        print(" ".join(f"--index {i}" for i in sample["indices"]))
        return
    if args.download:
        hf = ROOT / "tools/video_mcp_v2/.venv/bin/hf"
        command = [str(hf) if hf.exists() else shutil.which("hf"), "download", repo_id,
                   "--repo-type", "dataset", "--revision", revision, "--local-dir", str(out / "hf"),
                   "--max-workers", "3"]
        for pattern in includes:
            command.extend(["--include", pattern])
        subprocess.run(command, check=True)
    prepare(args.benchmark, verify=not args.annotations_only)


if __name__ == "__main__":
    main()
