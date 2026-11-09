"""Build stage (v4): sandbox, output contract, transformation tests, verdict rules, recipes, server tools.
Needs ffmpeg and a measurement interpreter with numpy and cv2 (VR_MEASURE_PYTHON or python3 on PATH)."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure  # noqa: E402
import recipes  # noqa: E402

TRACKER = '''
import argparse, json, cv2
p = argparse.ArgumentParser()
for a in ('--video', '--out', '--params'): p.add_argument(a)
p.add_argument('--start-frame', type=int); p.add_argument('--end-frame', type=int)
a = p.parse_args(); params = json.load(open(a.params))
cap = cv2.VideoCapture(a.video); recs = []; events = []; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); ys, xs = (g > params.get('threshold', 128)).nonzero()
    if len(xs): recs.append(dict(frame_index=i, status='ok', data=dict(point=[float(xs.mean()), float(ys.mean())])))
    if len(xs) and len(recs) == 1: events.append(dict(frame_index=i, label='appears'))
    i += 1
json.dump(dict(output_description='centre of the bright square', records=recs, events=events,
               summary=dict(frames_with_square=len(recs))), open(a.out + '/measurement.json', 'w'))
'''
IGNORES_IMAGE = TRACKER.replace('float(xs.mean())', 'float(i * 2.5 + 10)')
PROBE = '''
import argparse, json, os, urllib.request
p = argparse.ArgumentParser()
for a in ('--video', '--out', '--params'): p.add_argument(a)
p.add_argument('--start-frame', type=int); p.add_argument('--end-frame', type=int)
a = p.parse_args()
try: urllib.request.urlopen('https://pypi.org', timeout=5); net = 'open'
except Exception: net = 'blocked'
seen = sorted(os.listdir('/'))
home = sorted(os.path.join('/home', u, e) for u in (os.listdir('/home') if os.path.isdir('/home') else [])
              for e in os.listdir(os.path.join('/home', u)))
forbidden = [f for f in json.load(open(a.params)).get('forbidden', []) if os.path.exists(f)]
json.dump(dict(output_description='probe', summary=dict(network=net, root=seen, home=home, forbidden_seen=forbidden,
                                                        claude=any(os.path.exists(h + '/.claude') for h in {os.path.dirname(x) for x in home}))),
          open(a.out + '/measurement.json', 'w'))
'''


def interpreter():
    try:
        return measure.measure_python()
    except RuntimeError:
        return None


@unittest.skipUnless(interpreter(), 'no measurement interpreter with numpy and cv2 (set VR_MEASURE_PYTHON)')
class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=160x120:d=2:r=20', '-f', 'lavfi',
                        '-i', 'color=c=white:s=12x12:d=2:r=20', '-filter_complex', "[0][1]overlay=x='10+t*50':y=50",
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(self.root / 'clip.mp4')], check=True)
        (self.root / 'build_brief.json').write_text(json.dumps(dict(video='clip.mp4', specs=[dict(
            spec_id='SR1', requirement_id='R1', what='centre of the bright square in every frame', inputs='video',
            output_schema='records with a point per frame', validation_plan='compare drawn points with frames')])))
        self.builder = measure.Builder(self.root, 'clip.mp4', deadline_epoch=time.time() + 600)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sandbox_has_no_network_and_sees_only_its_job(self):
        repo = HERE.parents[1]
        forbidden = [str(repo), str(repo / 'datasets'), str(repo / 'scripts/evaluation/results'), str(Path.home() / '.claude')]
        run = self.builder.run('SR1', PROBE, dict(forbidden=forbidden))
        self.assertEqual(run['status'], 'ok', run.get('stderr_tail'))
        summary = run['summary']
        self.assertEqual(summary['network'], 'blocked')
        self.assertIn('job', summary['root'])
        self.assertEqual(summary['forbidden_seen'], [])          # no repo, datasets, results or Claude notes
        # Beyond the system folders, only the interpreter's own folders (and its user site) may be mounted, at the
        # paths the interpreter uses (e.g. a virtual environment and the base python it links to).
        python = measure.measure_python()
        allowed = {'bin', 'dev', 'etc', 'job', 'lib', 'lib64', 'proc', 'tmp', 'usr'}
        allowed |= {Path(p).parts[1] for p in measure._prefix(python) + measure._site_dirs(python)}
        self.assertTrue(set(summary['root']) <= allowed, sorted(set(summary['root']) - allowed))
        mounted = measure._prefix(python) + measure._site_dirs(python)
        self.assertTrue(all(h.endswith('/.local') or any(m.startswith(h) or h.startswith(m) for m in mounted)
                            for h in summary['home']), summary['home'])
        self.assertFalse(summary['claude'])

    def test_correct_script_passes_and_image_blind_script_fails_mirror(self):
        good = self.builder.run('SR1', TRACKER, dict(threshold=128))
        bad = self.builder.run('SR1', IGNORES_IMAGE, dict(threshold=128))
        self.assertTrue(self.builder.transform_test(good['run_id'], 'mirror_horizontal', 'x_mirrored', 'point')['passed'])
        self.assertFalse(self.builder.transform_test(bad['run_id'], 'mirror_horizontal', 'x_mirrored', 'point')['passed'])
        halved = self.builder.transform_test(good['run_id'], 'drop_alternate_frames', 'event_count_equal')
        self.assertTrue(halved['passed'], halved)

    def test_only_allowed_transforms(self):
        good = self.builder.run('SR1', TRACKER)
        for transform in ('time_reverse', 'rotate'):
            with self.assertRaisesRegex(ValueError, 'transform must be one of'):
                self.builder.transform_test(good['run_id'], transform, 'event_count_equal')

    def test_output_contract(self):
        broken = self.builder.run('SR1', TRACKER.replace("'centre of the bright square'", "''"))
        self.assertEqual(broken['status'], 'invalid_output')
        crash = self.builder.run('SR1', 'raise SystemExit(3)')
        self.assertEqual(crash['status'], 'failed')
        late = measure.Builder(self.root, 'clip.mp4', deadline_epoch=time.time() - 1)
        with self.assertRaisesRegex(TimeoutError, 'deadline'):
            late.run('SR1', TRACKER)

    def test_span_run_is_validated_on_its_own_span(self):
        span = TRACKER.replace("i = 0\n", "i = 0\nstart = a.start_frame or 0; end = a.end_frame if a.end_frame is not None else 10**9\n").replace(
            "    if len(xs): recs.append", "    if start <= i <= end and len(xs): recs.append")
        run = self.builder.run('SR1', span, start_frame=10, end_frame=29)
        self.assertEqual(run['status'], 'ok', run.get('stderr_tail') or run.get('error'))
        self.assertEqual((run['start_frame'], run['end_frame']), (10, 29))
        test = self.builder.transform_test(run['run_id'], 'mirror_horizontal', 'x_mirrored', 'point')
        self.assertTrue(test['passed'], test)
        self.assertEqual(test['span'], [10, 29])
        variant = self.root / 'custom_build' / 'variants' / 'mirror_horizontal_10_29.mp4'
        self.assertEqual(measure.video_info(variant)['frame_count'], 20)
        for n, frames in enumerate(([12], [20], [28])):
            self.builder.record_check(run['run_id'], f'I{n}', frames)
        record = self.builder.submit('SR1', run['run_id'], 'useful',
            [dict(inspection_id=f'I{n}', observation='point on the square', agrees=True) for n in range(3)], [test['test_id']], tool_description='centre of the bright square per frame', parameters_description='span start/end frames; threshold')
        self.assertEqual({k: record['validated_on'][k] for k in ('start_frame', 'end_frame', 'frame_count')},
                         dict(start_frame=10, end_frame=29, frame_count=40))
        self.assertEqual(record['tool']['input_kinds'], [])

    def test_runs_cover_at_most_600_seconds(self):
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=64x48:d=700:r=2',
                        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(self.root / 'long.mp4')], check=True)
        long = measure.Builder(self.root, 'long.mp4', deadline_epoch=time.time() + 600)
        with self.assertRaisesRegex(ValueError, 'at most 600 s'):
            long.run('SR1', TRACKER)
        self.assertEqual(long.run('SR1', TRACKER, start_frame=100, end_frame=1299)['status'], 'ok')

    def test_tool_reads_specialist_outputs(self):
        results = self.root / 'sam3_results' / 'job1'; results.mkdir(parents=True)
        (results / 'tracks.json').write_text(json.dumps({'frames': {str(i): [10 + 2.5 * i + 6, 56] for i in range(40)}}))
        reader = '''
import argparse, json
p = argparse.ArgumentParser()
for a in ('--video', '--out', '--params', '--inputs'): p.add_argument(a)
p.add_argument('--start-frame', type=int); p.add_argument('--end-frame', type=int)
a = p.parse_args()
listed = json.load(open(a.inputs + '/inputs.json'))
tracks = json.load(open(listed[0]['path'] + '/tracks.json'))['frames']
json.dump(dict(output_description='track centre from SAM3', records=[dict(frame_index=int(f), status='ok', data=dict(point=xy))
          for f, xy in tracks.items()]), open(a.out + '/measurement.json', 'w'))
'''
        run = self.builder.run('SR1', reader, inputs=[dict(kind='sam3', results_path='sam3_results/job1')])
        self.assertEqual(run['status'], 'ok', run.get('stderr_tail'))
        self.assertEqual(run['records'], 40)
        with self.assertRaisesRegex(ValueError, 'frame checks on at least 5'):
            self.builder.transform_test(run['run_id'], 'mirror_horizontal', 'x_mirrored', 'point')
        for n, frames in enumerate(([0], [10], [20])):
            self.builder.record_check(run['run_id'], f'I{n}', frames)
        checks = [dict(inspection_id=f'I{n}', observation='point on the square', agrees=True) for n in range(3)]
        with self.assertRaisesRegex(ValueError, 'at least 5 frames'):
            self.builder.submit('SR1', run['run_id'], 'useful', checks, [], tool_description='centre of the bright square per frame', parameters_description='span start/end frames; threshold')
        self.builder.record_check(run['run_id'], 'I3', [30, 39])
        record = self.builder.submit('SR1', run['run_id'], 'useful',
            checks + [dict(inspection_id='I3', observation='still on the square', agrees=True)], [], tool_description='centre of the bright square per frame', parameters_description='span start/end frames; threshold')
        self.assertEqual(record['tool']['input_kinds'], ['sam3'])
        with self.assertRaisesRegex(ValueError, 'inside this workspace'):
            self.builder.run('SR1', reader, inputs=[dict(kind='sam3', results_path='../../etc')])

    def test_output_size_scales_with_frames(self):
        self.assertGreaterEqual(measure.MIN_OUTPUT_BYTES, 20_000_000)
        path = self.root / 'big.json'
        path.write_text(json.dumps(dict(output_description='x', records=[dict(frame_index=i, status='ok', data={}) for i in range(41)])))
        with self.assertRaisesRegex(ValueError, 'one record per frame'):
            measure.check_output(path, 40)

    def test_verdict_rules(self):
        run = self.builder.run('SR1', TRACKER)
        test = self.builder.transform_test(run['run_id'], 'mirror_horizontal', 'x_mirrored', 'point')
        with self.assertRaisesRegex(ValueError, 'frame checks'):
            self.builder.submit('SR1', run['run_id'], 'useful', [], [test['test_id']])
        for n, frames in enumerate(([0], [20], [39])):
            self.builder.record_check(run['run_id'], f'I{n}', frames)
        checks = [dict(inspection_id=f'I{n}', observation='point sits on the square', agrees=True) for n in range(3)]
        with self.assertRaisesRegex(ValueError, 'transformation test'):
            self.builder.submit('SR1', run['run_id'], 'useful', checks, [])
        with self.assertRaisesRegex(ValueError, 'inspection_id from measure_inspect'):
            self.builder.submit('SR1', run['run_id'], 'useful', [dict(checks[0], inspection_id='Inope')], [test['test_id']])
        with self.assertRaisesRegex(ValueError, 'Describe the tool'):
            self.builder.submit('SR1', run['run_id'], 'useful', checks, [test['test_id']])
        record = self.builder.submit('SR1', run['run_id'], 'useful', checks, [test['test_id']], tool_description='centre of the bright square per frame', parameters_description='span start/end frames; threshold')
        self.assertEqual(record['verdict'], 'useful')
        self.assertEqual(record['params'], {})

    def test_recipes_round_trip(self):
        cache = self.root / 'cache' / 'custom_recipes'
        run = self.builder.run('SR1', TRACKER, dict(threshold=100))
        self.builder.record_check(run['run_id'], 'I0', [5])
        record = self.builder.submit('SR1', run['run_id'], 'uncertain',
                                     [dict(inspection_id='I0', observation='close', agrees=True)], [], tool_description='centre of the bright square per frame', parameters_description='span start/end frames; threshold')
        spec = self.builder.state()['specs']['SR1']
        rid = recipes.publish(cache, spec, TRACKER, record['params'], record, self.builder.info())
        again = recipes.publish(cache, spec, TRACKER, dict(threshold=90), record, self.builder.info())
        self.assertEqual(rid, again)
        found = recipes.search(cache, 'bright square centre per frame')
        self.assertEqual(found[0]['recipe_id'], rid)
        self.assertEqual(found[0]['ratings'], {'useful': 0, 'uncertain': 2})
        loaded = recipes.load(cache, rid)
        self.assertEqual(loaded['default_params'], dict(threshold=100))
        self.assertNotIn('question', json.dumps(loaded))
        self.assertEqual(loaded['tool']['parameters'], 'span start/end frames; threshold')
        recipes.publish_attempt(cache, spec, 'unusable: square lost', self.builder.info())
        self.assertEqual(len(recipes.attempts(cache, 'bright square')), 1)
        with self.assertRaises(ValueError):
            recipes.publish(cache, spec, TRACKER, {}, dict(record, verdict='unusable'), self.builder.info())

    def test_server_tools(self):
        os.environ['VR_RESEARCH_CACHE'] = str(self.root / 'cache')
        import server
        tools = asyncio.run(server.create_server(self.root).list_tools())
        names = {t.name for t in tools}
        self.assertTrue({'build_brief', 'recipe_load', 'measure_run', 'measure_inspect', 'measure_plot',
                         'measure_transform_test', 'measure_submit', 'measure_give_up'} <= names)
        # the answering stage's viewing and specialist tools, without its answer and review tools
        self.assertTrue({'video_frames', 'video_segment', 'sam3_submit', 'sam3_tracks', 'd4rt_submit',
                         'external_model_catalog', 'external_model_submit'} <= names)
        self.assertFalse(names & {'submit_evidence_answer', 'question_contract', 'record_observation',
                                  'built_tool_run', 'built_tool_list'})


class SpanEventTests(unittest.TestCase):
    """v5: an event may cover a span with end_frame (a located moment, a shot)."""
    def check(self, events):
        import measure
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'measurement.json'
            path.write_text(json.dumps(dict(output_description='spans', events=events)))
            return measure.check_output(path, 100)

    def test_span_events(self):
        self.assertEqual(len(self.check([dict(frame_index=10, end_frame=40, label='shot'),
                                         dict(frame_index=50, label='cut')])['events']), 2)
        for bad in (dict(frame_index=10, end_frame=5), dict(frame_index=10, end_frame=100),
                    dict(frame_index=10, end_frame=20.5)):
            with self.assertRaisesRegex(ValueError, 'end_frame'):
                self.check([bad])


class BuildPromptTests(unittest.TestCase):
    def test_build_prompt_is_the_build_guidance(self):
        """custom_build_v5 imports model_downloads (which loads the download server) before the build guidance; the
        prompt must still be the build stage's text, not the download stage's (the v4 bug)."""
        out = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); '
                              'import custom_build_v5 as c; print(c.GUIDANCE[:40])',
                              str(HERE.parents[1] / 'scripts/evaluation/inference')],
                             capture_output=True, text=True, check=True).stdout
        self.assertTrue(out.startswith('BUILD STAGE'), out)


class SandboxV5Tests(unittest.TestCase):
    """sandboxed_npx_v5: only the configured research cache, this run's question folder and this workspace's
    sessions are visible to an agent."""
    def test_isolation(self):
        repo = HERE.parents[1]; results = repo / 'scripts/evaluation/results'
        (repo / 'scripts/evaluation/agent_tmp').mkdir(exist_ok=True)   # a runtime folder; absent in a fresh clone
        (results / 'research_cache').mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results / 'research_cache') as cache, \
             tempfile.TemporaryDirectory(dir=results / 'research_cache') as other, \
             tempfile.TemporaryDirectory(dir=repo / 'scripts/evaluation/agent_tmp') as work, \
             tempfile.TemporaryDirectory(dir=repo / 'scripts/evaluation') as home:
            (Path(cache) / 'mine').write_text('x'); (Path(other) / 'theirs').write_text('x')
            (Path(home) / 'sessions' / 'someone-else').mkdir(parents=True)
            script = ('import os, sys; c, o, h = sys.argv[1:4]; '
                      'print(sorted(os.listdir(c)), sorted(os.listdir(o)), sorted(os.listdir(os.path.join(h, "sessions"))))')
            env = dict(os.environ, VR_SANDBOX_CHECK='1', VR_RESEARCH_CACHE=cache, DSH_HOME=home)
            env.pop('VR_SANDBOX_QDIR', None); env.pop('VR_STAGE_OUT', None)
            out = subprocess.run([str(repo / 'scripts/evaluation/sandboxed_npx_v5'), sys.executable, '-c', script,
                                  cache, other, home], cwd=work, env=env, capture_output=True, text=True, check=True).stdout
            mine = '--' + str(Path(work).resolve()).strip('/').replace('/', '-') + '--'
            self.assertEqual(out.strip(), f"['mine'] [] ['{mine}']")


if __name__ == '__main__':
    unittest.main()
