# Quality-gated ranked requirements probe

The ranked probe now uses **schema 4, workflow 2, quality policy 3, research policy 1**. It inspects source video,
general web results, primary papers and pinned GitHub/Hugging Face documentation, then plans requirements and model
choices. It does not answer questions, download weights, install software, run
inference or submit GPU jobs. The base unranked probe shares the same quality gate.

Research proceeds through explicit assessment, discovery, verification and selection
stages. It starts with the inspected video and tool gaps, performs specific and
broader general web searches, records promising model names, and traces each upstream
to primary documentation and quantitative evidence. Missing downstream weights do
not exclude the original model. The final shortlist has **at most three distinct
external models per question**, including fallbacks and external complements.
Discovery writes an independent `candidate_models.json`: model names, requirements
and reasons, with no citation requirement at this stage. This includes suggestions
from prior knowledge. Verification consumes that saved queue; every entry needs an
assessment or an explicit unresolved outcome. The discovery list is uncapped;
the three-model cap applies only after investigation and filtering.
See [the stage checkpoints and discovery audit](../video_mcp_probe/README.md#staged-discovery-and-filtering).

From `visual_reasoning`, with `DEEPSEEK_API_KEY` exported:

```bash
DRY_RUN=1 bash scripts/evaluation/run_deepseek_requirements_probe_ranked.sh
TAG=needs_probe_web_v2_01 LIMIT=1 bash scripts/evaluation/run_deepseek_requirements_probe_ranked.sh
# After inspecting the first report, run the remainder with the same new TAG:
TAG=needs_probe_web_v2_01 bash scripts/evaluation/run_deepseek_requirements_probe_ranked.sh
```

Default: 3 workers, 3600 seconds per question. Overrides: `WORKERS`, `LIMIT`,
`TIMEOUT`, `DATASET`, `TASKS`, `VIDEO`, `QGREP`, `TAG`. Old schema-1/2/3 runs cannot
resume as staged research runs; use a new TAG. Workflow-1 reports also require a
fresh TAG. Historical results are not
automatically reranked or upgraded.
Reports without research policy 1
also need a new TAG so previous repository-only research is not silently skipped.
A successful submission still needs
source inspection, attempted research for gaps, and verified document citations.

Every candidate must provide structured `quality` evidence:

- Release-date metadata: cite a documented model/checkpoint year and distinguish
  it from repository creation. Use null/unknown when undocumented; this does not
  disqualify a candidate or block first/fallback/complementary selections. Do not
  infer a release date from a copyright or build filename just to populate it.
- Published benchmark metric/value/unit, dataset/split/protocol, exact evaluated
  model, applicability to this checkpoint, requirement relevance and limitations.
  Numeric values and metric/dataset/model labels must appear in cited text. A base
  model's score cannot qualify an untested fine-tune. No universal score threshold
  is imposed across unrelated tasks; the agent must justify adequacy for this need.
- One domain assessment per requirement, tied to actual inspected video IDs and
  documentation. Unknown task/environment, resolution, viewpoint, timing or output
  transfer cannot qualify as supported suitability merely because names match.
  The instructions require compact observed/required → documented → fit → consequence
  comparisons in the existing rationale: task subtype, indoor/outdoor conditions,
  RGB/grayscale, target size/blur, viewpoint, timing and required outputs. Input
  conversion is distinguished from demonstrated performance; grayscale input may be
  compatible while discarding information needed by a colour-dependent requirement.
  Resizing does not establish domain transfer. An uncertain assessment needs new
  supporting evidence before it can become supported.
- Citations documenting available weights and inference instructions.
- Comparison with at least one distinct assessed alternative for that requirement,
  including whether benchmarks are comparable and a review of newer alternatives.
  Claiming the same protocol requires matching applicable metric/unit/dataset/split/
  protocol evidence. Popularity and recency alone never qualify a candidate.
  `conclusion` distinguishes preference, tradeoff, inconclusive comparison and a
  dominating alternative. Dominated models cannot be selected for that requirement;
  dominance needs comparable evidence and a verified alternative. A documented
  practical advantage can justify retaining a lower-scoring fallback as a tradeoff.

`shortlist`/`conditional` require eligibility for at least one linked requirement.
Every selection is checked again for its specific requirement. **First models,
fallbacks and external complementary tools all pass the same gate.** Optional
helpers do not bypass it. `conditional` describes integration/on-video testing
remaining, not missing quality evidence. Unverified candidates remain in the
research assessment as `insufficient_documentation` or `reject` with honest gaps.
No forced winner: `use_current_tools`, `no_suitable_candidate` or
`research_incomplete` are valid outcomes. The latter is required when a gap has no
selection and discovery failed/returned empty or an upstream lead remains unresolved.

Each requirement has one plan: a first choice plus ordered fallbacks with switch
triggers and future validation tests, sufficient current tools, or no suitable
candidate. Complementary capabilities remain separate from competing alternatives.
These are documented candidates for future tests, not models validated on the video.
The validator checks evidence requirements, provenance and consistency; it cannot
prove that source authors' metrics are true or that prose judgments are correct.
General model research uses `web_search`, `web_read` (including paper PDFs), and
`model_repository_open`. Dataset/answer searches and the VSTAT site/repositories
are blocked, including on redirects. The native unrestricted DSH web plugin stays
disabled so requests go through the checks. See the [shared web research policy](../video_mcp_probe/README.md#general-web-research-and-dataset-exclusions).
Search snippets cannot satisfy the quality gate; read primary sources and associate
papers with a pinned repository link. Missing source access remains a limitation.
Document fetches return bounded excerpts, with full text retained for
`document_search`, paginated `document_read`, and `document_links`. Long papers'
middle sections remain accessible. Cite table headings, the relevant model row and
caption in separate short excerpts when needed. Citations tolerate whitespace and
line wrapping, but not changed words, punctuation, numbers or source attribution.
Errors name the candidate, report field and document, with up to ten issues per
response. The model should repair those fields without rewriting the full report.

Outputs: `results/requirements_probe/<TAG>/reports.jsonl`, indented `reports.json`,
name-first `models.json`, and per-attempt trace Markdown, inspected frames and source
texts. The readable export retains old choices under `unverified_models`, with
original roles and decisions, but excludes them from first/fallback/complementary
recommendations. Raw historic reports are preserved; exporting is not re-research.
The question-grouped `models.json` now also includes a compact verified shortlist,
named discovery leads, search briefs, and backend/coverage diagnostics.

Implementation:

- `../video_mcp_probe/model_quality.py`: shared quality schema and eligibility gate.
- `../video_mcp_probe/report.py`: source and citation provenance plus quality checks.
- `ranked_report.py`: per-requirement selection checks and ranked Markdown.
- `server.py`: nineteen-tool inspection/research allowlist, schema-4 submission.
- `../video_mcp_probe/candidate_queue.py`: durable candidate list and pending-model tools.
- `../video_mcp_probe/research_workflow.py`: staged checkpoints and upstream lead audit.
- `../video_mcp_probe/document_access.py`: bounded document search, excerpts and links.
- `../video_mcp_probe/report_draft.py`: incremental report checkpoints and repairs.
- `../video_mcp_probe/probe_recovery.py`: explicit recovery of failed single-question research.
- `../video_mcp_probe/web_research.py`: general search/fetch and dataset/VSTAT exclusions.
- `scripts/evaluation/inference/requirements_probe*.py`: runner, safe resume and
  readable exports. Both probe launchers retain the default three workers.

The agent now saves report sections/items with `probe_report_patch`, fixes individual
fields after rejection, and calls `submit_probe_report()` without retransmitting
the whole report. To reuse a failed attempt's research,
run the same TAG and single-question filters with `RECOVER_TRACE=latest`. Recovery
preserves the failed attempt and source/document provenance; a draft still must pass
all validation before entering `models.json`. See the [shared recovery instructions](../video_mcp_probe/README.md).

Offline tests (no paid calls, network, downloads or GPU jobs):

```bash
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_probe/test_probe.py -v
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_probe/test_web_research.py -v
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_probe/test_document_access.py -v
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_probe_ranked/test_ranked_probe.py -v
```

## Next stage: download selected weights

The separate [model acquisition stage](../video_mcp_download/README.md) consumes
this probe's `reports.json` plus saved repository documents. Its agent follows
the selected model's GitHub/HF checkpoint instructions and downloads the required
weights/configs into `models/downloaded_models`, with a shared 500 GB default
limit configured in `scripts/evaluation/model_downloads.yaml`. Default selection
is `shortlist`; conditional models require `--include-conditional`.

```bash
bash scripts/evaluation/run_deepseek_model_downloads.sh \
  --probe scripts/evaluation/results/requirements_probe/needs_probe_staged_volleyball74_01 \
  --index 74 --tag volleyball74_downloads_01
```

Add `--dry-run` to preview the selection and capacity. This separate invocation
does not run inference or expand the research-only probe's tool permissions.
