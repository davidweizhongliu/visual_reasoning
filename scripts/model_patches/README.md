# Local model customizations

All repositories under `models/` are pinned upstream Git submodules;
`models/downloaded_models/` is an ignored checkpoint store. Model weights,
datasets, predictions, and inference caches are not included in the parent repo.

These patches preserve the local source changes that existed when the full
harness was published, without requiring unpublished commits in upstream repos:

- `WASB-SBDT.patch`: local-video ResTrackNetV2 inference and its usage notes.
- `SpaTrackerV2.patch`: Matplotlib compatibility and the local Slurm launcher.
- `MaP.patch`: co-tracker setup and local inference helpers.

After cloning, initialize the models you need (or all submodules) and restore
these optional customizations from the repository root:

```bash
git submodule update --init --recursive
bash scripts/model_patches/apply.sh
```

The script checks each patch before applying it and skips an already applied
patch. It stops on conflicting local edits rather than overwriting them. The
current workspace already contains these changes. The automated discovery and
inference pipeline uses its own pinned downloads and does not require these
patches.
