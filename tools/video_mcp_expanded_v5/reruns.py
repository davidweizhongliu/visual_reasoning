"""Question-scoped reruns of already prepared, immutable model adapters: host GPU first, then Slurm."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import shared
from model_builder_jobs import ModelBuilderJobs
from model_builder_worker import validate_predictions
from sam3_jobs import write_json
from sam3_queue import QueueRace
from sam3_stage import file_sha256
from video import VideoInspector
from video_evidence import artifact_path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load(path):
    from external_results import read_json
    return read_json(path)


@contextmanager
def locked(workspace):
    with (Path(workspace)/'external_model_reruns.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def stage_recipes(source_workspace, workspace, models):
    """Keep prepared assets outside the question workspace; freeze their identities."""
    source_workspace, workspace = Path(source_workspace), Path(workspace)
    path = source_workspace/'inference_selection.json'
    recipes = {}
    if path.is_file():
        settings = load(path)['settings']
        job_root = Path(settings['job_root'])
        for model in models:
            if not model.get('request_id'):
                continue
            entry = job_root/model['request_id']
            if not (entry/'plan.json').is_file():
                continue  # Old reports remain queryable even after builds were cleaned up.
            plan = load(entry/'plan.json')
            if plan['plan_sha256'] != model['plan_sha256']:
                raise ValueError('Prepared inference plan differs from validated result')
            record = load(entry/'job.json')
            build = entry/'build'
            if not (build/'build_manifest.json').is_file():
                continue
            if file_sha256(build/'build_manifest.json') != model['files_sha256']['build_manifest.json']:
                raise ValueError('Prepared build differs from validated inference')
            recipes[model['model_id']] = dict(plan=plan, build_directory=str(build),
                build_manifest_sha256=model['files_sha256']['build_manifest.json'],
                builder=record['builder'], executor_identity=record['identity'],
                queue_mode=settings['queue_mode'], job_root=str(job_root), parent_request_id=model['request_id'])
    value = dict(schema_version=1, recipes=recipes)
    write_json(workspace/'external_model_recipes.json', value)
    return file_sha256(workspace/'external_model_recipes.json')


class PreparedJobs(ModelBuilderJobs):
    LOCAL_FALLBACK_CODES = {124, 75, 137}  # timeout, no local GPU slot or memory, killed
    LOCAL_RESOURCE_ERROR = re.compile(r'out of memory|OutOfMemory|CUDA error|CUBLAS|cuDNN|Killed', re.I)

    def _env(self, record):
        env = {k:v for k,v in os.environ.items()
               if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','DEEPSEEK','ANTHROPIC','OPENAI'))}
        env.update(record['builder'])
        return env

    def _submit_slurm(self, entry, record):
        """Run on the host GPU first (same slots/cap as SAM3/D4RT), then Slurm if needed."""
        limit = int(os.environ.get('VR_LOCAL_GPU_MAX_SECONDS', '0'))  # Launchers opt in.
        if (limit > 0 and 'local_result' not in record and os.environ.get('CUDA_VISIBLE_DEVICES') != ''
                and self._host_has_gpu()):
            command = ['flock', '--nonblock', str(entry/'local.lock'), 'bash', str(self.tool_dir/'run_local_gpu_job.sh'),
                str(entry), os.environ.get('VR_LOCAL_GPU_SLOTS', '2'), str(limit),
                str(self.tool_dir/self.slurm_script), '--plan', str(entry/'plan.json'),
                '--build', record['build_directory'], '--video', str(entry/'input.mp4'),
                '--output', str(entry/'local'/'results')]
            with (entry/'local.out').open('ab') as out:
                subprocess.Popen(command, cwd=entry, env=self._env(record), stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            record.update(status='running_local', local_started=time.time(), local_limit_seconds=limit)
            write_json(entry/'job.json', record)
            return
        self._queue(entry, record)

    def _queue(self, entry, record):
        # Keep the standard partition race and resource limits, but mount the
        # already installed environment at /build; no download/build phase occurs.
        record['status'] = 'submitting'
        write_json(entry/'job.json', record)
        args = ['sbatch', '--parsable', '--export=ALL', '--chdir', str(entry),
            '--output', str(entry/'slurm.out'), '--error', str(entry/'slurm.err'),
            str(self.tool_dir/self.slurm_script), '--plan', str(entry/'plan.json'),
            '--build', record['build_directory'], '--video', str(entry/'input.mp4'),
            '--output', str(entry/'results')]
        env = self._env(record)
        if self.queue_mode in {'dual','triple'}:
            QueueRace(self, write_json).submit(entry, record, args, env)
        else:
            self._submit_one(entry, record, args, env)
        write_json(entry/'job.json', record)

    def _local_running(self, entry, record):
        if time.time() - record.get('local_started', 0) < 30:
            return True  # The detached launcher may not hold its lock yet.
        with (entry/'local.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def _advance_local(self, entry):
        """Under submit.lock: adopt a finished local run, or fall back to Slurm."""
        record = load(entry/'job.json')
        if record.get('status') != 'running_local':
            return
        try:
            manifest = json.loads((entry/'local'/'results'/'manifest.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            manifest = {}
        # A run that caught a GPU resource error writes a failed manifest; retry it on Slurm.
        resource_failure = (manifest.get('status') == 'failed'
                            and self.LOCAL_RESOURCE_ERROR.search(str(manifest.get('error', ''))))
        if manifest.get('status') in {'complete', 'failed'} and not resource_failure:
            # The normal manifest path reads results (or the failure) from here.
            record.update(status='complete_local' if manifest['status'] == 'complete' else 'failed',
                          results_relative='local/results')
        elif self._local_running(entry, record):
            return
        else:
            try:
                code = int((entry/'local.exit').read_text().strip())
            except (FileNotFoundError, ValueError):
                code = None  # The launcher itself died (e.g. host reboot).
            log = (entry/'local.out').read_text(errors='replace')[-4000:] if (entry/'local.out').exists() else ''
            record['local_result'] = dict(exit_code=code)
            if (resource_failure or code is None or code in self.LOCAL_FALLBACK_CODES
                    or self.LOCAL_RESOURCE_ERROR.search(log)):
                if os.environ.get('VR_GPU_QUEUE') == 'local':
                    # v5: a host without Slurm (set by the launcher where there is no sbatch) has no fallback queue.
                    record.update(status='failed', error=(
                        f'No Slurm on this host (VR_GPU_QUEUE=local) and the local rerun did not complete (exit {code}: '
                        'time limit, no free GPU memory or slot). Submit again later or on a shorter span; '
                        'see external_model_logs.'))
                    write_json(entry/'job.json', record)
                    return
                self._queue(entry, record)
                return
            record.update(status='failed', error='Local GPU rerun failed (exit code %s); see external_model_logs' % code)
        write_json(entry/'job.json', record)

    def _status(self, request_id):
        entry = self.root/request_id
        if load(entry/'job.json').get('status') == 'running_local':
            with (entry/'submit.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self._advance_local(entry)
        result = super()._status(request_id)
        if result['status'] == 'complete':
            record = load(self.root/request_id/'job.json')
            build = Path(record['build_directory'])/'build_manifest.json'
            if file_sha256(build) != record['build_manifest_sha256']:
                raise ValueError('Prepared build manifest changed during rerun')
            destination = artifact_path(self.workspace, result['results_path'])
            manifest = load(destination/'manifest.json')
            if manifest['build_manifest_sha256'] != record['build_manifest_sha256']:
                raise ValueError('Rerun used a different prepared build')
            shutil.copy2(build, destination/'build_manifest.json')
        self.requests[request_id].update(result)
        self._audit()
        return result


LONG_SPAN_FRAMES = 300       # processed frames above which a rerun needs a stated reason
MAX_RERUN_SECONDS = 600   # v4: processed frames per rerun at most this many seconds of video


class ExternalReruns:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.inspector = VideoInspector(self.workspace)

    def recipes(self, video_path):
        from external_results import ExternalModels
        manifest = ExternalModels(self.workspace).manifest(video_path)
        path = self.workspace/'external_model_recipes.json'
        if not manifest.get('recipes_sha256') or file_sha256(path) != manifest['recipes_sha256']:
            raise ValueError('No intact prepared adapters are available for reruns in this question')
        return manifest, load(path)['recipes']

    def jobs(self, recipe):
        jobs = PreparedJobs(self.workspace, self.inspector)
        jobs.root = Path(recipe['job_root'])
        jobs.queue_mode = recipe['queue_mode']
        return jobs

    def submit(self, video_path, model_id, start_frame, end_frame, frame_step=1, span_reason=''):
        with locked(self.workspace):
            manifest, recipes = self.recipes(video_path)
            model = next((m for m in manifest['models'] if m.get('model_id') == model_id), None)
            if model is None:
                raise ValueError('Unknown model_id; read external_model_catalog')
            # A rerun result points back to the same immutable prepared recipe.
            recipe_id = model.get('prepared_model_id', model_id)
            if recipe_id not in recipes:
                raise ValueError('Prepared build is unavailable; this model supports querying existing results only')
            recipe = recipes[recipe_id]
            n = self.inspector.info(video_path)['frame_count']
            if any(type(x) is not int for x in (start_frame,end_frame,frame_step)) or not (
                    0 <= start_frame <= end_frame < n and frame_step > 0):
                raise ValueError('Give start_frame and end_frame (the span this answer needs) and a positive frame_step')
            frames = (end_frame - start_frame)//frame_step + 1
            # v4: at most 600 s worth of processed frames per rerun (the same budget as SAM3/D4RT); a larger
            # frame_step reaches further, more sparsely. No whole-film runs on long videos.
            elapsed = self.inspector._load(video_path)['elapsed']
            rate = (len(elapsed) - 1) / elapsed[-1] if elapsed[-1] > 0 else 25.0
            budget = int(MAX_RERUN_SECONDS * rate)
            if frames > budget:
                raise ValueError(f'{frames} processed frames exceed the rerun budget of {budget} '
                                 f'({MAX_RERUN_SECONDS} s of frames at this video\'s rate): run a shorter span or a '
                                 'larger frame_step')
            if frames > LONG_SPAN_FRAMES:
                if len(str(span_reason).strip()) < 20:
                    raise ValueError(f'{frames} frames is a long run (over {LONG_SPAN_FRAMES} processed frames): run '
                                     'only the span the question needs (or a larger frame_step), or give span_reason '
                                     'saying why the whole span is needed')
            if (model['start_frame'],model['end_frame'],model['frame_step']) == (start_frame,end_frame,frame_step):
                return dict(status='complete', model_id=model_id, reused=True,
                            request_id=model['request_id'], note='The requested measurements already exist; use query/inspect.')
            build = Path(recipe['build_directory'])
            if file_sha256(build/'build_manifest.json') != recipe['build_manifest_sha256']:
                raise ValueError('Prepared build changed; integrate the model again')
            plan = deepcopy(recipe['plan'])
            expected = plan.pop('plan_sha256')
            if digest(plan) != expected or file_sha256(build/'adapter.py') != plan['adapter_sha256']:
                raise ValueError('Prepared adapter or plan changed')
            if plan['source_sha256'] != manifest['source_sha256']:
                raise ValueError('Prepared adapter belongs to a different video')
            jobs = self.jobs(recipe)
            # No silent use of a changed executor with an old preparation.
            current = dict(runner_sha256=file_sha256(jobs.tool_dir/'model_builder_worker.py'),
                           sandbox_script_sha256=file_sha256(jobs.tool_dir/jobs.slurm_script))
            if any(recipe['executor_identity'].get(k) != v for k,v in current.items()):
                raise ValueError('Inference executor changed since preparation; run the integration stage again')
            if plan.get('input_results') and not set(range(start_frame,end_frame+1,frame_step)) <= set(
                    range(plan['start_frame'],plan['end_frame']+1,plan['frame_step'])):
                # Its adapter reads another model's stored run, which covers only that run's frames.
                raise ValueError(f"This model consumes another model's predictions and can only rerun inside frames "
                                 f"{plan['start_frame']}-{plan['end_frame']} every {plan['frame_step']}")
            plan.update(start_frame=start_frame,end_frame=end_frame,frame_step=frame_step)
            plan['plan_sha256'] = digest(plan)
            identity = dict(request={'source_sha256':plan['source_sha256']},plan_sha256=plan['plan_sha256'],
                prepared_build_sha256=recipe['build_manifest_sha256'], parent_request_id=recipe['parent_request_id'], **current)
            key = digest(identity)
            for request_id, request in jobs.requests.items():
                if request_id != key and request.get('prepared_model_id') == recipe_id:
                    status = jobs.status(request_id)
                    if status['status'] not in {'complete','failed'}:
                        raise ValueError('This model already has a pending rerun; wait for '+request_id)
            if key not in jobs.requests and len(jobs.requests) >= 12:
                raise ValueError('At most 12 distinct specialized-model reruns per question')
            entry = jobs.root/key
            entry.mkdir(parents=True,exist_ok=True)
            with (entry/'submit.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                jobs.requests.setdefault(key,dict(request_id=key,video_path=video_path,
                    parameters={k:v for k,v in plan.items() if k != 'adapter_code'},
                    adapter_sha256=plan['adapter_sha256'],prepared_model_id=recipe_id,status='preparing'))
                jobs._audit()
                if not (entry/'job.json').exists():
                    source = Path(self.inspector._load(video_path)['path'])
                    shutil.copy2(source,entry/'input.mp4')
                    if file_sha256(entry/'input.mp4') != manifest['source_sha256']:
                        raise ValueError('Video changed while staging the rerun')
                    write_json(entry/'plan.json',plan)
                    record = dict(status='submitting',identity=identity,job_id=None,builder=recipe['builder'],
                        build_directory=str(build),build_manifest_sha256=recipe['build_manifest_sha256'])
                    jobs._submit_slurm(entry,record)
            result = jobs.status(key)
            if result['status'] == 'complete':
                result = self.adopt(video_path,jobs,key,result,manifest)
            return result

    def adopt(self, video_path, jobs, request_id, result, manifest):
        request = jobs.requests[request_id]
        parameters = request['parameters']
        root = artifact_path(self.workspace,result['results_path'])
        output = load(root/'predictions.json')
        validate_predictions(output,parameters)
        provenance = load(root/'manifest.json')
        build = load(root/'build_manifest.json')
        parent_id = request['prepared_model_id']
        parent = next(m for m in manifest['models'] if m.get('model_id') == parent_id)
        if (provenance['source_sha256'] != manifest['source_sha256']
                or build['adapter_sha256'] != request['adapter_sha256']
                or build['repositories'] != provenance['repositories']
                or build.get('cached_artifacts') != parameters['cached_artifacts']):
            raise ValueError('Rerun build/source/checkpoint provenance mismatch')
        model_id = 'M'+hashlib.sha256((parent['repository']['repository_id']+':'+parameters['plan_sha256']).encode()).hexdigest()[:20]
        if not any(m.get('model_id') == model_id for m in manifest['models']):
            model = dict(parent,model_id=model_id,prepared_model_id=parent_id,request_id=request_id,
                status='available',plan_sha256=parameters['plan_sha256'],results_path=result['results_path'],
                start_frame=parameters['start_frame'],end_frame=parameters['end_frame'],frame_step=parameters['frame_step'],
                record_count=len(output['records']),output_description=output['output_description'],
                files_sha256={name:file_sha256(root/name) for name in ('predictions.json','manifest.json','build_manifest.json')},
                validation=dict(verdict='uncertain', observations='New interval executed; inspect these predictions against source frames.',
                    limitations='This rerun has not been visually validated. Prior adapter limitations: '+parent['validation']['limitations']))
            manifest['models'].append(model)
            write_json(self.workspace/'external_models.json',manifest)
        return dict(result,model_id=model_id,next_action='Use external_model_query and external_model_inspect on this model_id; execution is not evidence of accuracy.')

    def status(self, video_path, request_id, wait_seconds=None):
        limit = int(os.environ.get('VR_EXTERNAL_WAIT_SECONDS', '30'))
        if not 0 <= limit <= 86400: raise ValueError('VR_EXTERNAL_WAIT_SECONDS must be 0..86400')
        wait_seconds = limit if wait_seconds is None else wait_seconds
        if type(wait_seconds) not in (int,float) or not math.isfinite(wait_seconds) or not 0 <= wait_seconds <= limit:
            raise ValueError(f'wait_seconds must be 0..{limit} (configured external inference wait budget)')
        deadline = time.monotonic()+wait_seconds
        last_log = float('-inf')
        while True:
            with locked(self.workspace):
                manifest,recipes = self.recipes(video_path)
                requests = load(self.workspace/'model_builder_requests.json')['requests']
                request = next((r for r in requests if r['request_id']==request_id and r.get('prepared_model_id') in recipes),None)
                if request is None: raise ValueError('Unknown rerun request for this question')
                if request.get('withdrawn'):   # v5: withdrawn by the agent; its outputs are never adopted
                    return {k: request.get(k) for k in ('request_id', 'status', 'withdrawn', 'error')}
                jobs = self.jobs(recipes[request['prepared_model_id']])
                if jobs.requests[request_id]['parameters']['source_sha256'] != manifest['source_sha256']:
                    raise ValueError('Rerun request belongs to another source video')
                result = jobs.status(request_id)
                if result['status']=='complete':return self.adopt(video_path,jobs,request_id,result,manifest)
                if result['status']=='failed' or time.monotonic()>=deadline:return result
            # Waiting consumes no model tokens; the MCP call remains pending.
            if time.monotonic()-last_log >= 60:
                print('Waiting for specialized inference '+request_id[:12]+': '+result['status'],file=sys.stderr,flush=True)
                last_log = time.monotonic()
            time.sleep(min(10,max(0,deadline-time.monotonic())))

    def withdraw(self, video_path, request_id, reason):
        """v5: set aside a rerun this agent started that has not finished, with a concrete reason. It becomes
        terminal for the evidence audit, its outputs are never adopted, and the answer stays the agent's call."""
        reason = ' '.join(str(reason or '').split())
        if len(reason) < 20:
            raise ValueError('Give a concrete reason (what you will rely on instead, or why the result is not needed)')
        with locked(self.workspace):
            _, recipes = self.recipes(video_path)
            requests = load(self.workspace/'model_builder_requests.json')['requests']
            request = next((r for r in requests if r['request_id'] == request_id and r.get('prepared_model_id') in recipes), None)
            if request is None:
                raise ValueError('Unknown rerun request for this question')
            if request.get('status') in {'complete', 'failed', 'submission_failed'}:
                raise ValueError(f"This rerun already finished ({request['status']}); nothing to withdraw")
            jobs = self.jobs(recipes[request['prepared_model_id']])
            jobs.requests[request_id].update(status='failed', withdrawn=True, withdrawn_at=time.time(),
                                             error='Withdrawn by the answering agent: ' + reason)
            jobs._audit()
        return dict(request_id=request_id, status='failed', withdrawn=True,
                    note='Withdrawn: the evidence audit no longer waits for it and its outputs will not be used. A job '
                         'already running may still finish in the background.')

    def logs(self, video_path, request_id, tail_bytes=8000):
        _,recipes = self.recipes(video_path)
        if type(tail_bytes) is not int or not 100 <= tail_bytes <= 16000:
            raise ValueError('tail_bytes must be 100..16000')
        requests = load(self.workspace/'model_builder_requests.json')['requests']
        request = next((r for r in requests if r['request_id']==request_id and r.get('prepared_model_id') in recipes),None)
        if request is None:raise ValueError('Unknown rerun request for this question')
        root = Path(recipes[request['prepared_model_id']]['job_root'])/request_id
        files=[]
        for folder in [root,*(root/p for p in ('pli','gpu_test','pli_lc'))]:
            for name in ('local.out','slurm.out','slurm.err','submission.out','submission.err'):
                path=folder/name
                if path.is_file() and not path.is_symlink():
                    with path.open('rb') as stream:
                        stream.seek(max(0,path.stat().st_size-tail_bytes))
                        files.append(dict(path=str(path.relative_to(root)),tail=stream.read(tail_bytes).decode(errors='replace')))
        return dict(request_id=request_id,files=files)
