"""Operator step: run a cached, verified integration on new videos without research or an agent.

For experiments only (e.g. giving an answering arm pose outputs on videos the pipeline never
researched). Each video is staged with the inference stage's own staging from a template
inference workspace (the model's exact checkpoint files, documents and request), the cached
recipe is submitted through InferenceStage (build, smoke test, local GPU run, prediction
contract 2), three frames are inspected and the validation is recorded as 'uncertain'
(operator-applied, not agent-validated). Writes inference.json-style rows that the answering
stage's ExternalResultsIndex accepts, one per question on each video.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / 'tools'
for sub in ('video_mcp_inference', 'video_mcp_download', 'video_mcp_expanded', 'video_mcp_probe', 'video_mcp_v2'):
    sys.path.insert(0, str(TOOLS / sub))


def recipe_for(cache, repo_id):
    for path in sorted((cache / 'entries').glob('*.json')):
        value = json.loads(path.read_text())
        payload = value['payload']
        if payload['kind'] == 'integration' and payload['repository']['repo_id'] == repo_id:
            return payload['recipe'], value['entry_id']
    raise SystemExit('No verified integration recipe for ' + repo_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--template', type=Path, required=True,
                        help='Inference workspace of a completed run of this model (selection, documents, request)')
    parser.add_argument('--request', required=True, help='Completed request id in the template to copy citations/notes from')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--task', required=True, help='source_task whose questions get the model')
    parser.add_argument('--out', type=Path, required=True, help='New folder for workspaces and inference.json')
    parser.add_argument('--cache', type=Path, default=ROOT / 'scripts/evaluation/results/research_cache/training')
    args = parser.parse_args()
    from handoff import stage as stage_workspace
    from inference_stage import InferenceStage
    from external_results import question_key
    from storage import digest

    template = json.loads((args.template / 'inference_selection.json').read_text())
    requests = json.loads((args.template / 'model_builder_requests.json').read_text())['requests']
    original = next(r for r in requests if r['request_id'] == args.request)
    model = template['models'][0]
    recipe, recipe_entry = recipe_for(args.cache, model['repository']['repo_id'])
    manifest = json.loads((args.dataset / 'vstat_qa_clean.json').read_text())
    questions = [q for group in manifest['data'].values() for q in group]
    by_video = {}
    for index, q in enumerate(questions, 1):
        if q['source_task'] == args.task and (args.dataset / q['video_path']).is_file():
            by_video.setdefault(q['video_path'], []).append((index, q))
    out_path = args.out / 'inference.json'
    rows = json.loads(out_path.read_text()) if out_path.is_file() else []
    done = {r['key'] for r in rows}
    print(f'{sum(map(len, by_video.values()))} questions on {len(by_video)} videos; recipe {recipe_entry[:10]}', flush=True)
    for video_path, items in sorted(by_video.items()):
        if all(question_key(q) in done for _, q in items):
            continue
        source = args.dataset / video_path
        workspace = args.out / 'traces' / Path(video_path).stem / 'workspace'
        first_index, first_q = items[0]
        selection = dict(template, index=first_index, key=question_key(first_q), question=first_q,
                         source_video=str(source), source_sha256=digest(source),
                         settings=dict(template['settings'], dataset=str(args.dataset), start_frame=0,
                                       end_frame=None, frame_step=1))
        stage_workspace(selection, workspace)
        # The template inference workspace holds every document the integration cited.
        for name in ('model_repositories.json', 'download_repository_access.json'):
            if (args.template / name).is_file():
                (workspace / name).write_text((args.template / name).read_text())
        stage = InferenceStage(workspace)
        n = stage.inspector.info('input.mp4')['frame_count']
        stage.frames([0, n // 2, n - 1])
        existing = [r for r in stage.jobs.requests.values() if r['parameters'].get('selected_repository_id') == model['repository_id']]
        if existing:
            request_id = existing[-1]['request_id']
        else:
            parameters = original['parameters']
            dependencies = [r['repository_id'] for r in parameters['repositories'] if r['repository_id'] != model['repository_id']]
            request_id = stage.submit(model['repository_id'], recipe['adapter_code'],
                parameters['integration_notes'] + ' [Operator re-application of the cached recipe ' + recipe_entry[:12] + ']',
                parameters['citations'], dependencies, recipe['packages'], recipe['editable_repositories'],
                recipe['requirement_files'], recipe['requires_cuda'], environment=recipe['environment'])['request_id']
        started = time.monotonic()
        while True:
            status = stage.jobs.status(request_id, 30)
            if status['status'] in {'complete', 'failed'} or time.monotonic() - started > 3 * 3600:
                break
            print(f"  {Path(video_path).stem}: {status['status']} {status.get('stage', '')}", flush=True)
        if status['status'] != 'complete':
            print(f"{video_path}: {status['status']} - {str(status.get('error', ''))[:300]}", flush=True)
            continue
        frames = [0, n // 3, 2 * n // 3]
        # One frame per inspection keeps each page's prediction JSON under the tool's size limit.
        inspections = [m['inspection_id'] for f in frames for m, _ in stage.inspect(request_id, [f])]
        stage.validation(request_id, 'uncertain',
            'Operator-applied cached RTMPose recipe (agent-validated on another boxing video); predictions drawn on '
            f'frames {frames} were rendered for this run but not judged by an agent.',
            'Not validated on this video by the inference agent. Pose ids switch between bodies; wrists drop out on '
            'motion blur and occlusion.', inspections)
        report = stage.report()
        for index, q in items:
            rows.append(dict(index=index, key=question_key(q), status='complete', models=report['models'],
                             source_sha256=selection['source_sha256'], trace_dir=str(workspace.parent),
                             requirements=[], remaining_gaps=[], operator_applied=recipe_entry))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=1))
        print(f"{video_path}: complete ({len(items)} questions)", flush=True)
    print('Wrote', out_path, flush=True)


if __name__ == '__main__':
    main()
