# Requirements and model-suitability probe

This separate entry point uses v2 video inspection and pinned repository research
to plan what each question requires. It does not run the answering/repair/grading
loop. Its MCP server exposes only a capability catalog, video metadata/frames,
general web search, public documentation/paper reading, GitHub/Hugging Face
repository discovery/documentation, and report submission.
There are no download, install, execution, GPU/Slurm, answer, or unrestricted web/
shell/filesystem tools. Reading bounded documentation transfers text, not weights
or repository snapshots. Existing evaluation launchers are unaffected.

From `visual_reasoning`, with `DEEPSEEK_API_KEY` exported in your shell:

```bash
# Validate selection with no model calls/network/GPU jobs.
DRY_RUN=1 bash scripts/evaluation/run_deepseek_requirements_probe.sh

# First question; inspect its report before committing to the whole corpus.
TAG=needs_probe_web_unranked_01 LIMIT=1 bash scripts/evaluation/run_deepseek_requirements_probe.sh

# Full directory; the completed smoke question is skipped with the same TAG.
TAG=needs_probe_web_unranked_01 bash scripts/evaluation/run_deepseek_requirements_probe.sh
```

Defaults: 3 workers, all locally available questions, 3600 seconds per question.
`WORKERS`, `LIMIT`, `TIMEOUT`, `DATASET`, `VIDEO`, `TASKS`, `QGREP`, and `TAG` are
supported. API calls for inspection/research still cost tokens. The DSH profile
is checked before any paid probe. Its native web/shell plugins remain disabled so
research requests pass through the MCP exclusions described below. The MCP tools
`web_search`, `web_read`, and `model_repository_open` provide general model research.

## General web research and dataset exclusions

`web_search` accepts free-text model/method/domain queries. It uses the keyless
DDGS search backend (Brave/DuckDuckGo/Google); no extra search API key is required.
`VR_PROBE_SEARCH_BACKENDS` can override that backend list. Search results are leads,
not citation evidence. Engines are called individually and results interleaved.
Disabled engines are reported without silently substituting a different provider.
Each search retains backend diagnostics and HTTP status codes: DDGS can otherwise
collapse rate limiting (429) or access denial (403) into "No results found".
Raw error bodies/URLs are not echoed. Keyless search remains best effort; failures
and empty results leave discovery incomplete, not evidence that no model exists.
`web_read` reads bounded HTML/text and paper PDFs; it does
not execute JavaScript. Both web and repository reads save the full document and
return its ID plus a bounded first excerpt. `document_search` searches the entire
saved text; `document_read` reads character ranges and returns `next_offset` for
pagination. `document_links` pages through allowed source links. These tools do not
refetch documents and retain the same document ID/hash for citations, including
restored research. For tables, read the relevant headings, model row and
caption/protocol. A first excerpt without results is not missing source evidence.
Pin discovered model repositories with
`model_repository_open`, read their README/source, then follow linked primary
papers/project pages with `web_read(repository_id=...)` for model quality citations.
The GitHub pin/read path has a public-page/raw-file fallback for API rate limits.

Dataset/answer lookup is explicitly prohibited. Tool code rejects known evaluation
names, current question excerpts and video identifiers, dataset/annotation paths,
dataset hosts/cards and data artifacts. The VSTAT project URL
`https://vision-x-nyu.github.io/vstat-site/`, its GitHub/HF repositories and known
paper URLs are blocked. URL checks apply to each redirect before fetching it;
search snippets and returned page text are screened before being shown to the agent.
Model papers discussing ordinary training datasets and published benchmark scores
are allowed. Reading raw datasets, labels, examples or answers is not.

Per-question exclusions live in `probe_research_policy.json` without gold answers.
Add comma-separated deployment-specific terms using `VR_PROBE_BLOCKED_TERMS`.
Native web, shell and filesystem tools cannot bypass these MCP checks. These are
explicit URL/text checks plus agent instructions, not a proof that every unknown
mirror or indirectly phrased answer can be recognized. Search providers can fail
or throttle requests; failures remain in the research history.

Both probes reuse `tools/video_mcp_v2/.venv`; `bash tools/video_mcp_v2/setup.sh`
installs the pinned search/PDF dependencies on a fresh environment. New reports
include `schema_version: 4`, `workflow_version: 2`, `research_policy_version: 1`
and `quality_policy_version: 3`. Use a fresh
TAG for old completed runs with a different policy; they are not silently regraded.

## Staged discovery and filtering

Both probes use `probe_research_stage` to checkpoint saved draft sections:

1. Inspect the video/question and current inventory. Save requirements and their
   tool adequacy, then `search_briefs` for gaps: observed use case plus a specific
   and a broader query. Save initial suggestions with `probe_candidates_add`
   (name, requirement IDs, reason; optional aliases). A remembered name needs no
   source URL, quote or proven suitability yet. Enter `discover` before network research.
2. Run those general web queries, supplement with repository discovery, and record
   promising names with `probe_candidates_add`, including names found in other
   projects' READMEs. It writes `candidate_models.json` and creates pending draft
   `discovery_leads` rows. The discovery list is uncapped. Read `probe_candidates_read`,
   then enter `verify` to hand off that saved list.
3. Work through the queue's `pending_models` and `next_model`. Trace every saved
   name upstream to original documentation, model cards, papers and
   websites. Read benchmark tables and check the actual model/checkpoint, domain,
   training/purpose, inputs/outputs, weights, inference, release year and practical
   constraints. Missing downstream fine-tuned weights do not rule out the original
   pretrained model. Retain exclusions and unresolved leads with explicit reasons.
   Attach source URLs/quotes as they are found. Pending suggestions and unsuccessful
   investigations can have null sources. An unresolved entry needs an actual search
   containing its saved name/alias or a repository read; a generic query is insufficient.
   Quality assessments cannot be written before the verification handoff.
4. Filter unsupported and dominated models; keep **at most three distinct external
   models per question**, across first choices, fallbacks and complements. Enter
   `select`, then submit the draft. Zero to two is fine; never fill a quota.

The verified shortlist requires applicable numeric evidence and documentation.
Scores from different protocols cannot establish dominance; a documented compute,
input or integration advantage can justify a lower-scoring fallback. No model has
been tested on this video. General search must be attempted for each gap and each
recorded upstream lead must have a real search or repository read. The independent
candidate list prevents saved names from disappearing, even before the verification
checkpoint. These checks cannot detect
every model name the agent overlooked or prove its semantic judgments.

`probe_workflow.json` retains stage checkpoints and the handed-off candidate list.
`candidate_models.json` retains proposed names/reasons independently of later judgments.
`research_coverage` explicitly
flags incomplete searches/leads. Ranked plans use `research_incomplete` instead of
`no_suitable_candidate` when an unresolved search has no defensible selection.
`models.json` includes a compact `shortlisted_models` list, readable search briefs,
named discovery leads, exclusion reasons and search diagnostics, grouped by question.

Results are in `scripts/evaluation/results/requirements_probe/<TAG>/reports.jsonl`.
The runner also maintains `reports.json`, an indented JSON array containing the same
records for normal editors and viewers. It is written atomically after every record
and refreshed when a run resumes, so an interruption cannot leave a partial JSON file.
`models.json` is the human-facing research view: it resolves internal repository and
requirement handles into actual model/repository names, URLs, proposed uses, and
validation notes. It starts with a unique-model index and then groups models by question.
Each completed row contains:

- Video/domain/quality assessment with source inspection IDs and sampling limits.
- Question semantics and ambiguities, without computing the answer.
- Ordered requirements: facts/events/objects/relations, precise definitions,
  temporal/spatial precision, dependencies, existing tools, adequacy, failure
  modes, and tests needed to trust those observations.
- External candidates with repository URLs and commits; reason to shortlist,
  conditionally consider, reject, or mark insufficient documentation; training
  domain, resolution/blur, camera/occlusion, timing, input/output, weights,
  license/compute, integration/retraining needs, future validation, and unknowns.
- Exact excerpts from documents actually read, the search history (including
  failures), unresolved gaps, and a proposed workflow.

Readable `report.md`, prompt/stdout/stderr, compressed DSH sessions, source sheets,
and read documents are retained in per-attempt `traces/` directories. Only the
temporary copied input video is removed after the attempt. The agent is handed
`input.mp4`, the question/options, and tool descriptions; the gold answer and
dataset manifest are excluded. Report fields reject answer/prediction keys.
The instruction to avoid answers inside prose remains a behavioral constraint;
structural validation cannot certify the meaning of arbitrary natural language.

Resume with the same schema-4, workflow-2, quality-policy-3, research-policy-1 TAG. Older reports require a new TAG; they are not silently upgraded. Completed keys are skipped; failed/timed-out attempts
remain visible and are retried. One process holds a per-TAG lock to prevent duplicate
runs. Parallel questions use separate workspaces and MCP/DSH sessions. Ctrl-C stops
the active local processes and preserves completed reports.

Reports are checkpointed in `workspace/probe_report_draft.json`. The model builds
sections/items with `probe_report_patch`, reads individual fields with
`probe_report_read`, and finalizes with `submit_probe_report()` without resending
the full report. A rejected full submission is also checkpointed. Corrections use
small field updates; changing a draft invalidates any previously accepted snapshot.
Drafts never appear as completed results until the full validation gate passes.

To recover research from a failed single-question attempt, rerun the same TAG and
question filters with `RECOVER_TRACE=latest` (or an explicit trace directory within
that TAG). This copies verified source inspections and saved research into a new
attempt, preserving the original failure. If no checkpoint exists, it extracts the
last parseable submitted report from the saved DSH session. It does not repair
malformed JSON, invent missing fields, or mark the draft complete. The agent resumes
review/correction with all normal validation requirements and can reinspect or
research unresolved claims. Recovery requires the same video hash, the current
research policy, and exactly one selected question. It makes new API calls; keep
`DEEPSEEK_API_KEY` exported. Omitting `RECOVER_TRACE` retains ordinary fresh-attempt
retry behavior.

The report gate checks known source-image references/hashes, overview plus detail
inspection, dependency ordering, attempted capability research for uncertain or
insufficient tools, and actual repository/quote provenance. Schema 4 also enforces
the shared documented model quality gate: applicable benchmark
scores, video-domain evidence, available weights, inference instructions and an
assessed alternative. See [the ranked quality policy](../video_mcp_probe_ranked/README.md).
Release dates remain comparison metadata. An unknown release date does not block
selection; a claimed year still requires truthful cited evidence. Citation matching
normalizes whitespace only, preserving words, punctuation and numeric values.
Validation reports candidate names, exact report paths and document IDs, grouping
up to ten errors per response so repairs can target the affected fields.
Missing evidence prevents shortlist/conditional recommendations. Legacy readable
exports are marked unverified; their raw historical decisions are preserved.
It does not certify a
model's suitability, exhaustive search, report completeness, or real performance.
Discovery supports general model queries and catalog capabilities with optional
free-text domains/conditions (up to 200 characters), derived from source inspection.
There is no predefined domain list. The same forbidden-term, question-text, video-ID
and URL policy checks these terms before GitHub or Hugging Face is queried.
The general capability `small_fast_object_tracking` covers small moving targets;
the agent must derive any task-specific object/domain terms itself. The former
capability spelling is accepted only as an unadvertised compatibility alias for
saved research chains and uses the same neutral query templates.
Popularity is not quality. Suitability does not automatically transfer across environments;
the prompt requires documented domain fit and explicit unknowns. Domain-specific
HF searches may return unrelated architectures and must be screened manually by
the agent. GitHub/HF rate limits and sparse documentation are recorded as research
limits, never treated as proof that no suitable model exists.
These policies were developed using development-set failures. Report development
and held-out results separately; neutral wording alone does not establish
generalization. The failed10 subset was selected for baseline failures: compare
it against a fresh fixed-harness run on the same questions under comparable model,
budget and grading settings, not only against the recorded failures. This change
does not rerun or relabel historical evaluations.
For full-corpus research, an optional `GITHUB_TOKEN` exported in the launch shell
lets the repository reader use authenticated GitHub API requests. Without it,
GitHub's anonymous API allowance may be exhausted; Hugging Face research and
inspection/general web research can continue, with the GitHub failure retained.

Code: `server.py` owns the execution allowlist; `report.py` owns the instructions,
inventory, schema, and gate; `research.py` owns searches, repository pinning and
document provenance; `web_research.py` owns search/fetch backends and exclusions;
`research_workflow.py` owns stage checkpoints, discovery-lead audits and shortlist size;
`candidate_queue.py` owns the persistent discovery list and investigation queue;
`scripts/evaluation/inference/requirements_probe.py` owns dataset
selection, prompts, concurrency, preflight, timeouts, traces, and resume.

```bash
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_probe/test_probe.py -v
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_probe/test_web_research.py -v
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_probe/test_document_access.py -v
```

Tests use local synthetic frames and mocked repository APIs. They include a real
stdio MCP session and do not call DeepSeek, download models, or submit Slurm jobs.
