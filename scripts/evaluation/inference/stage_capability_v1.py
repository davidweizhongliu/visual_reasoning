"""Stage an acquired capability into a LIVE answering workspace (ondemand_v1), merging with what is already there.

The v5 staging code (ExternalResultsIndex.stage, built_tools.stage) writes a question's manifests from scratch at the
start of answering. Here capabilities arrive mid-session, so the previous manifests are read first and the new models,
recipes and tools are appended. Runs in its own process: it imports the v5 answer-stage modules, whose names collide
with the older ones expanded_pipeline_v5 imports.

  stage_capability_v1.py --handoff H --question Q.json --workspace W --video NAME
prints the new model_ids / tool_ids as JSON."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
V5 = ROOT / 'tools/video_mcp_expanded_v5'
sys.path.insert(0, str(V5))
sys.path.insert(0, str(ROOT / 'tools/video_mcp_ondemand_v1'))

import built_tools  # noqa: E402
from capabilities import read_json, workspace_lock, write_json  # noqa: E402
from external_results import ExternalResultsIndex, file_sha256  # noqa: E402

EXTERNAL = 'external_models.json'
RECIPES = 'external_model_recipes.json'


def merge_stage(handoff, question, workspace, video):
    workspace = Path(workspace)
    with workspace_lock(workspace):
        old_external = read_json(workspace / EXTERNAL)
        old_recipes = read_json(workspace / RECIPES)
        old_built = read_json(built_tools.artifact_path(workspace, built_tools.MANIFEST))
        index = ExternalResultsIndex(handoff)
        staged = index.stage(question, workspace / video, workspace)     # writes fresh manifests for this capability
        new_external = read_json(workspace / EXTERNAL)
        new_recipes = read_json(workspace / RECIPES)
        new_built = read_json(built_tools.artifact_path(workspace, built_tools.MANIFEST)) or dict(tools=[], not_built=[])

        if old_external:
            known = {m.get('model_id') for m in old_external['models']}
            merged = dict(old_external)
            merged['models'] = old_external['models'] + [m for m in new_external['models'] if m.get('model_id') not in known]
        else:
            merged = new_external
        recipes = dict((old_recipes or {}).get('recipes', {}), **(new_recipes or {}).get('recipes', {}))
        if recipes:
            body = dict(new_recipes or old_recipes, recipes=recipes)
            write_json(workspace / RECIPES, body)
            merged['recipes_sha256'] = file_sha256(workspace / RECIPES)
        write_json(workspace / EXTERNAL, merged)

        if old_built:
            known = {t['tool_id'] for t in old_built.get('tools', [])}
            built = dict(old_built, tools=old_built.get('tools', []) + [t for t in new_built['tools'] if t['tool_id'] not in known],
                         not_built=old_built.get('not_built', []) + new_built.get('not_built', []))
            write_json(built_tools.artifact_path(workspace, built_tools.MANIFEST), built)
        new_models = [m for m in new_external['models'] if not old_external or m.get('model_id') not in
                      {x.get('model_id') for x in old_external['models']}]
        return dict(models=[{k: m.get(k) for k in ('model_id', 'model', 'checkpoint', 'status', 'validation',
                                                     'start_frame', 'end_frame', 'frame_step', 'output_description',
                                                     'reason')} for m in new_models],
                    tools=[{k: t.get(k) for k in ('tool_id', 'spec', 'description', 'parameters', 'verdict',
                                                    'limitations', 'validated_on')} for t in new_built['tools']],
                    not_built=new_built.get('not_built', []), status=staged['status'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--handoff', type=Path, required=True)
    p.add_argument('--question', type=Path, required=True)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--video', required=True)
    a = p.parse_args()
    print(json.dumps(merge_stage(a.handoff, json.loads(a.question.read_text()), a.workspace, a.video)))


if __name__ == '__main__':
    main()
