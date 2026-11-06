"""Capability broker for one answering session (ondemand_v1). Runs OUTSIDE the answering agent's sandbox.

Serves the requests the answering tools write (tools/video_mcp_ondemand_v1/capabilities.py) with the existing v5
stages, unchanged:
  research -> expanded_probe_v5.py on a one-question dataset whose "question" is the agent's NEED (never the real
              question; requests carrying its wording or options are refused) -> options (models, tools to build)
  acquire  -> model: model_downloads_v5.py + model_inference_v5.py | build: custom_build_v5.py
           -> stage_capability_v1.py merges the result into the live answering workspace
Each request's stage agents see only that request's folder (VR_SANDBOX_QDIR). No stage time limits are imposed here.

  capability_broker_v1.py --queue DIR --dataset DIR --index N [--research-cache DIR]
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / 'scripts/evaluation'
PYTHON = ROOT / 'tools/video_mcp_v2/.venv/bin/python'
sys.path.insert(0, str(ROOT / 'tools/video_mcp_ondemand_v1'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capabilities as cap  # noqa: E402

UNLIMITED = str(10 ** 7)   # the stage scripts require a positive limit; this one never binds


def video_questions(dataset, index):
    """Every question on the session's video (all are protected from leaking into research)."""
    rows = [q for group in json.loads((dataset / 'vstat_qa_clean.json').read_text())['data'].values() for q in group]
    video = rows[index - 1]['video_path']
    return [dict(question=q['question'], choices=q.get('choices') or []) for q in rows if q['video_path'] == video]


def need_text(request):
    span = ''
    if request.get('start_seconds') is not None or request.get('end_seconds') is not None:
        span = (f" Span of interest: {request.get('start_seconds') or 0:g} s to "
                f"{'the end' if request.get('end_seconds') is None else format(request['end_seconds'], 'g') + ' s'}.")
    return ('CAPABILITY NEEDED (plan how to measure this on the provided video; research the best way to obtain it): '
            + request['need'].strip() + span)


class Broker:
    def __init__(self, queue, dataset, index, research_cache=None):
        self.queue = Path(queue)
        self.dataset = Path(dataset).resolve()
        self.questions = video_questions(self.dataset, index)
        self.research_cache = research_cache
        self.cfg = self.pipeline_settings()
        self.started = set()
        (self.queue / 'requests').mkdir(parents=True, exist_ok=True)
        (self.queue / 'status').mkdir(parents=True, exist_ok=True)

    @staticmethod
    def pipeline_settings():
        import expanded_pipeline_v5 as pipeline
        return pipeline.settings(EVAL / 'expanded_pipeline.yaml')

    # ---- running stages -------------------------------------------------------------------------------------------
    def stage(self, folder, name, argv, extra_env):
        env = dict(os.environ)
        for key in ('VIDEO', 'TASKS', 'QGREP', 'LIMIT', 'RECOVER_TRACE', 'EVAL_INDICES', 'VR_EXTERNAL_REPORT', 'DRY_RUN',
                    'VR_CAPABILITY_QUEUE', 'VR_PROMPT_EXTRA_FILE'):
            env.pop(key, None)
        env.pop('VR_RESEARCH_CACHE', None)
        if self.research_cache:
            env['VR_RESEARCH_CACHE'] = str(self.research_cache)
        # The stage's agents see this request's folder only: the need and the video, never the answering trace.
        env.update(VR_SANDBOX_QDIR=str(folder), WORKERS='1', **extra_env)
        log = folder / f'{name}.log'
        with log.open('a') as stream:
            code = subprocess.run([str(a) for a in argv], cwd=ROOT, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        if code:
            raise RuntimeError(f'{name} stage failed (exit {code}); log: {log}')

    def mini_dataset(self, folder, request):
        """One question - the agent's need - on a copy of the agent's video (never a link into the dataset)."""
        workspace = Path(request['workspace'])
        data = folder / 'dataset'
        data.mkdir(parents=True, exist_ok=True)
        video = data / Path(request['video_path']).name
        if not video.exists():
            shutil.copy2(workspace / request['video_path'], video)
        question = dict(video_path=video.name, question=need_text(request), answer_type='measurement', answer='',
                        choices=[], source_task='capability')
        cap.write_json(data / 'vstat_qa_clean.json', dict(dataset_name='capability', data={'capability': [question]}))
        cap.write_json(folder / 'question.json', question)
        return data, question

    # ---- research ---------------------------------------------------------------------------------------------------
    def research(self, request):
        rid = request['request_id']
        reason = cap.leak_reason(request['need'], self.questions)
        if reason:
            return cap.set_status(self.queue, rid, status='rejected', reason=reason)
        folder = self.queue / rid
        data, _ = self.mini_dataset(folder, request)
        cap.set_status(self.queue, rid, status='researching', note='Research is checking the cache and the web.')
        self.stage(folder, 'research', [PYTHON, EVAL / 'inference/expanded_probe_v5.py'],
                   dict(DATASET=str(data), EXPANDED_INDICES='1', TAG=f'{rid}_research', TIMEOUT=UNLIMITED,
                        VR_STAGE_OUT=str(folder / 'research')))
        import expanded_pipeline_v5 as pipeline
        rows = pipeline.read_rows(folder / 'research/reports.json')
        done = [r for r in rows if r.get('status') == 'complete']
        if not done:
            raise RuntimeError('Research did not complete; log: ' + str(folder / 'research.log'))
        row = done[-1]
        cap.write_json(folder / 'probe_inputs.json', [row])
        options = self.options(folder, row)
        brief = pipeline.research_brief(row['report'])
        return cap.set_status(self.queue, rid, status='options', options=options,
                              research=dict(requirements=brief['requirements'], plans=brief['plans'],
                                            remaining_gaps=brief['remaining_gaps']),
                              next='Pick an option with capability_acquire, or continue without one.')

    def options(self, folder, row):
        report = row['report']
        options = []
        try:
            import model_downloads_v5
            selected = model_downloads_v5.select(folder / 'probe_inputs.json',
                                                 include_conditional=self.cfg_download('include_conditional'))
        except ValueError:
            selected = []
        for candidate in (c for s in selected for c in s['candidates']):
            options.append(dict(option_id=f'M{len(options) + 1}', kind='model',
                                model=candidate['repository']['repo_id'], repository_id=candidate['repository_id'],
                                decision=candidate['decision'], rationale=candidate.get('rationale', ''),
                                inputs_and_outputs=candidate.get('inputs_and_outputs', ''),
                                weights=candidate.get('weights_availability', ''),
                                fit=candidate.get('training_domain_fit', '')))
        for plan in report.get('requirement_plans', []):
            if plan.get('status') == 'build_custom_measurement':
                options.append(dict(option_id=f'B{len(options) + 1}', kind='build',
                                    requirement_id=plan.get('requirement_id'),
                                    measurement_spec=plan.get('measurement_spec')))
            elif plan.get('status') == 'use_current_tools':
                options.append(dict(option_id=f'A{len(options) + 1}', kind='advice',
                                    requirement_id=plan.get('requirement_id'), current_tools=plan.get('current_tools'),
                                    comparison_summary=plan.get('comparison_summary', ''),
                                    note='Research found your current tools sufficient for this; nothing to acquire.'))
        return options

    def cfg_download(self, key):
        import model_downloads_v5
        return model_downloads_v5.config(self.cfg['download_config'])[key]

    # ---- acquisition ------------------------------------------------------------------------------------------------
    def acquire(self, request):
        cid = request['request_id']
        research = cap.read_json(self.queue / 'status' / f"{request['research_id']}.json")
        option = next(o for o in research['options'] if o['option_id'] == request['option_id'])
        source = self.queue / request['research_id']
        folder = source / cid
        folder.mkdir(parents=True, exist_ok=True)
        cap.set_status(self.queue, cid, status='acquiring', option=option,
                       note='Downloading and preparing the model.' if option['kind'] == 'model'
                       else 'Writing and validating the tool.')
        import expanded_pipeline_v5 as pipeline
        row = pipeline.read_rows(source / 'probe_inputs.json')[0]
        data = source / 'dataset'
        question = cap.read_json(source / 'question.json')
        if option['kind'] == 'model':
            handoff = self.acquire_model(pipeline, folder, data, row, option)
        else:
            handoff = self.acquire_build(pipeline, folder, data, row, option)
        out = subprocess.run([str(PYTHON), str(EVAL / 'inference/stage_capability_v1.py'), '--handoff', str(handoff),
                              '--question', str(source / 'question.json'), '--workspace', request['workspace'],
                              '--video', question['video_path']], cwd=ROOT, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError('Staging into the session failed: ' + out.stderr[-1500:])
        staged = json.loads(out.stdout.strip().splitlines()[-1])
        if option['kind'] == 'model':
            usable = [m for m in staged['models'] if m.get('status') == 'available']
            if not usable:
                return cap.set_status(self.queue, cid, status='failed', staged=staged,
                                      reason='No usable model came out of acquisition (see staged: blockers and '
                                             'validation verdicts).')
            return cap.set_status(self.queue, cid, status='ready', kind='model',
                                  model_ids=[m['model_id'] for m in usable], staged=staged,
                                  next='Initial outputs cover the span in staged.models; read them with '
                                       'external_model_query/external_model_inspect, or run other spans with '
                                       'capability_run.')
        if not staged['tools']:
            return cap.set_status(self.queue, cid, status='failed', staged=staged,
                                  reason='The tool could not be built and validated (see staged.not_built).')
        return cap.set_status(self.queue, cid, status='ready', kind='build',
                              tool_ids=[t['tool_id'] for t in staged['tools']], staged=staged,
                              next='Run it with capability_run; read and check outputs with built_tool_query/'
                                   'built_tool_inspect.')

    def acquire_model(self, pipeline, folder, data, row, option):
        import model_downloads_v5
        self.stage(folder, 'download', [PYTHON, EVAL / 'inference/model_downloads_v5.py', '--probe',
                                        folder.parent / 'probe_inputs.json', '--config', self.cfg['download_config'],
                                        '--model', option['model'], '--workers', '1', '--timeout', UNLIMITED,
                                        '--tag', f'{folder.name}_downloads'],
                   dict(DATASET=str(data), VR_STAGE_OUT=str(folder / 'downloads')))
        downloads = [r for r in pipeline.read_rows(folder / 'downloads/downloads.json') if r['key'] == row['key']]
        prepared = pipeline.inference_inputs(downloads, {row['key']})
        inference = []
        if prepared:
            inputs = folder / 'inference_inputs.json'
            cap.write_json(inputs, prepared)
            original = Path(self.cfg['inference_config'])
            raw = yaml.safe_load(original.read_text())
            raw['dataset'] = str(data)
            raw['download_config'] = self.cfg['download_config']
            raw.setdefault('slurm', {})['job_directory'] = str(
                (original.parent / raw.get('slurm', {}).get('job_directory', '../../tools/video_mcp_inference/jobs')).resolve())
            raw['agent'] = dict(workers=1, timeout_seconds=int(UNLIMITED))
            local = folder / 'model_inference.yaml'
            local.write_text(yaml.safe_dump(raw, sort_keys=False))
            self.stage(folder, 'inference', [PYTHON, EVAL / 'inference/model_inference_v5.py', '--downloads', inputs,
                                             '--config', local, '--workers', '1', '--timeout', UNLIMITED,
                                             '--tag', f'{folder.name}_inference'],
                       dict(DATASET=str(data), VR_STAGE_OUT=str(folder / 'inference')))
            inference = [r for r in pipeline.read_rows(folder / 'inference/inference.json') if r['key'] == row['key']]
        expected = {row['key']: {option['repository_id']}}
        handoff = folder / 'handoff.json'
        cap.write_json(handoff, pipeline.make_handoff([row], downloads, inference, expected, require_builds=False))
        return handoff

    def acquire_build(self, pipeline, folder, data, row, option):
        only = copy.deepcopy(row)   # build exactly the chosen plan
        only['report']['requirement_plans'] = [p for p in row['report'].get('requirement_plans', [])
                                               if p.get('requirement_id') == option['requirement_id']
                                               and p.get('status') == 'build_custom_measurement']
        probe = folder / 'probe_inputs.json'
        cap.write_json(probe, [only])
        prebuild = folder / 'handoff_prebuild.json'
        cap.write_json(prebuild, pipeline.make_handoff([only], [], [], {}, require_builds=False))
        self.stage(folder, 'build', [PYTHON, EVAL / 'inference/custom_build_v5.py', '--probe', probe, '--dataset', data,
                                     '--workers', '1', '--timeout', UNLIMITED, '--handoff', prebuild],
                   dict(DATASET=str(data), VR_STAGE_OUT=str(folder / 'builds')))
        builds = [r for r in pipeline.read_rows(folder / 'builds/builds.json') if r['key'] == row['key']]
        handoff = folder / 'handoff.json'
        cap.write_json(handoff, pipeline.make_handoff([only], [], [], {}, builds))
        return handoff

    # ---- loop -------------------------------------------------------------------------------------------------------
    def handle(self, path):
        request = cap.read_json(path)
        try:
            (self.research if request['kind'] == 'research' else self.acquire)(request)
        except Exception as exc:  # the agent must always get a terminal status
            cap.set_status(self.queue, request['request_id'], status='failed',
                           reason=f'{type(exc).__name__}: {str(exc)[:1500]}', traceback=traceback.format_exc()[-4000:])

    def poll(self):
        threads = []
        for path in sorted((self.queue / 'requests').glob('*.json')):
            if path.name in self.started:
                continue
            state = cap.read_json(self.queue / 'status' / path.name, {}) or {}
            self.started.add(path.name)
            if state.get('status') in cap.TERMINAL:
                continue   # served before a broker restart
            thread = threading.Thread(target=self.handle, args=(path,), daemon=True)
            thread.start()
            threads.append(thread)
        return threads

    def serve(self, interval=2.0):
        while True:
            self.poll()
            time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--research-cache', type=Path)
    a = p.parse_args()
    Broker(a.queue, a.dataset, a.index, a.research_cache).serve()


if __name__ == '__main__':
    main()
