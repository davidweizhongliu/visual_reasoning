"""v4 answer stage: built tools are staged, listed, run on a chosen span, inspected, and must be used or dismissed.
Needs a measurement interpreter with numpy and cv2 (VR_MEASURE_PYTHON or python3 on PATH)."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shared  # noqa: E402,F401  (puts video_mcp_v2 on the path)
import built_tools as bt  # noqa: E402

TRACKER = '''
import argparse, json, cv2
p = argparse.ArgumentParser()
for a in ('--video', '--out', '--params', '--inputs'): p.add_argument(a)
p.add_argument('--start-frame', type=int); p.add_argument('--end-frame', type=int)
a = p.parse_args(); params = json.load(open(a.params))
start = a.start_frame or 0; end = a.end_frame if a.end_frame is not None else 10**9
cap = cv2.VideoCapture(a.video); recs = []; i = 0
while True:
    ok, f = cap.read()
    if not ok or i > end: break
    ys, xs = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > params['threshold']).nonzero()
    if i >= start and len(xs): recs.append(dict(frame_index=i, status='ok', data=dict(point=[float(xs.mean()), float(ys.mean())])))
    i += 1
json.dump(dict(output_description='centre of the bright square', records=recs, series=dict(x=[[r['frame_index'], r['data']['point'][0]] for r in recs])),
          open(a.out + '/measurement.json', 'w'))
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interpreter():
    try:
        import measure
        return measure.measure_python()
    except RuntimeError:
        return None


@unittest.skipUnless(interpreter(), 'no measurement interpreter with numpy and cv2 (set VR_MEASURE_PYTHON)')
class BuiltToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); root = Path(self.tmp.name)
        self.workspace = root / 'workspace'; self.workspace.mkdir()
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=160x120:d=2:r=20', '-f', 'lavfi',
                        '-i', 'color=c=white:s=12x12:d=2:r=20', '-filter_complex', "[0][1]overlay=x='10+t*50':y=50",
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(self.workspace / 'clip.mp4')], check=True)
        tool_dir = root / 'build' / 'tools' / 'SR1'; tool_dir.mkdir(parents=True)
        (tool_dir / 'script.py').write_text(TRACKER)
        self.row = dict(key='a' * 64, source_sha256=sha(self.workspace / 'clip.mp4'), built_tools=[
            dict(spec_id='SR1', requirement_id='R1', status='validated', verdict='useful',
                 spec=dict(what='centre of the bright square in every frame', inputs='video', parameters='span',
                           output_schema='records', validation_plan='frames', specialists=[]),
                 results_path=str(tool_dir), script_sha256=sha(tool_dir / 'script.py'),
                 tool=dict(description='centre of the bright square per frame', parameters='span; threshold',
                           default_params=dict(threshold=128), input_kinds=[]),
                 limitations='', frame_checks=[{}, {}, {}],
                 transformation_tests=[dict(transform='mirror_horizontal', relation='x_mirrored', passed=True)],
                 validated_on=dict(video_path='clip.mp4', start_frame=0, end_frame=39, frame_count=40, inputs=[]),
                 source_sha256=sha(self.workspace / 'clip.mp4')),
            dict(spec_id='SR2', requirement_id='R2', status='failed', reason='No verdict was submitted',
                 spec=dict(what='something else', inputs='video', parameters='span', output_schema='x', validation_plan='y'))])
        self.manifest = bt.stage(self.row, self.workspace)
        self.tools = bt.BuiltTools(self.workspace)
        self.tid = self.manifest['tools'][0]['tool_id']

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_run_query_inspect(self):
        listed = self.tools.list()
        self.assertEqual([t['tool_id'] for t in listed['tools']], [self.tid])
        self.assertEqual(listed['not_built'][0]['reason'], 'No verdict was submitted')
        run = self.tools.run('clip.mp4', self.tid, 10, 29)
        self.assertEqual(run['status'], 'ok', run)
        self.assertEqual(run['records'], 20)
        self.assertEqual(run['params'], dict(threshold=128))
        page = self.tools.query(run['run_id'], limit=5)
        self.assertEqual(page['matching_records'], 20)
        metadata, jpeg = self.tools.inspect(run['run_id'], [10, 20, 29])
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        self.assertEqual(self.tools.list()['tools'][0]['runs'], [run['run_id']])

    def test_param_override_and_input_kinds(self):
        run = self.tools.run('clip.mp4', self.tid, params=dict(threshold=250))
        self.assertEqual(run['params'], dict(threshold=250))
        with self.assertRaisesRegex(ValueError, 'specialist inputs of kinds'):
            (self.workspace / 'res').mkdir()
            self.tools.run('clip.mp4', self.tid, inputs=[dict(kind='results', results_path='res')])

    def test_useful_tool_must_be_used_or_dismissed(self):
        source = self.row['source_sha256']
        with self.assertRaisesRegex(ValueError, 'neither run and inspected'):
            bt.audit_built(self.workspace, source)
        run = self.tools.run('clip.mp4', self.tid, 0, 39)
        self.tools.inspect(run['run_id'], [0, 39])
        self.assertEqual(bt.audit_built(self.workspace, source)['inspected'], 1)

    def test_dismissal_needs_a_reason(self):
        with self.assertRaisesRegex(ValueError, 'concrete reason'):
            self.tools.dismiss(self.tid, 'no')
        self.tools.dismiss(self.tid, 'It tracks the square, but the question concerns the background colour.')
        self.assertEqual(bt.audit_built(self.workspace, self.row['source_sha256'])['dismissed'], 1)

    def test_tampered_tool_is_refused(self):
        bad = dict(self.row); bad['built_tools'] = [dict(self.row['built_tools'][0], script_sha256='0' * 64)]
        with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
            bt.stage(bad, self.workspace)

    def test_trace_keeps_tools_and_raw_runs_without_overlays(self):
        run = self.tools.run('clip.mp4', self.tid, 0, 39)
        trace = Path(self.tmp.name) / 'trace'; trace.mkdir()
        saved = bt.preserve_built(self.workspace, trace)
        folder = trace / 'built_tools'
        self.assertTrue((folder / self.tid / 'script.py').is_file())
        self.assertTrue((folder / 'runs' / run['run_id'] / 'raw' / 'measurement.json').is_file())
        self.assertFalse((folder / 'runs' / run['run_id'] / 'overlays').exists())  # nothing rendered after answering
        self.assertEqual(saved['runs'][0], dict(run_id=run['run_id']))


if __name__ == '__main__':
    unittest.main()
