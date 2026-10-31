"""One-off cache update (Oct 28): license labels for downloaded models, overlays for recipes.

1. Licenses: each research entry of the models below gets its pinned LICENSE file (or, for
   WiLoR, its README) as a cited document and license_status/name/citations, republished
   with its original evidence date. These are operator labels from the license text;
   research still reads licenses for every other model.
2. Overlays: every verified integration recipe gets a self-contained block that, when the
   adapter exits, adds the contract-2 "overlay" list to each ok record of predictions.json
   (drawn from common coordinate fields, as the inspect tools do for older outputs). The
   block is tested by running it as a script on the recipe's original saved output and
   validating the result under contract 2; model code is unchanged.
Dry run unless --apply. Back up the cache before applying.
"""
import argparse
import ast
from datetime import datetime, timezone
import glob
import hashlib
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
for sub in ('tools/video_mcp_v2', 'tools/video_mcp_probe'):
    sys.path.insert(0, str(ROOT / sub))
import prediction_overlay as po                       # noqa: E402
from model_builder_worker import validate_predictions  # noqa: E402
from model_library import Library                     # noqa: E402

CACHE = ROOT / 'scripts/evaluation/results/research_cache/training'
LICENSES = {   # repo -> (status, name as written)
    'nttcom/WASB-SBDT': ('permits_use', 'MIT License'),
    'shukkkur/VolleyVision': ('permits_use', 'GNU AGPL v3 (LICENSE.md); README badge states CC BY-NC-ND 4.0'),
    'NirAharon/BoT-SORT': ('permits_use', 'MIT License'),
    'open-mmlab/mmpose': ('permits_use', 'Apache License 2.0'),
    'asigatchov/vball-net-pytorch': ('permits_use', 'MIT License'),
    'asigatchov/fast-volleyball-tracking-inference': ('permits_use', 'MIT License'),
    'CEA-LIST/KaliCalib': ('permits_use', 'CeCILL 2.1'),
    'THU-MIG/yoloe': ('permits_use', 'GNU AGPL v3'),
    'ultralytics/ultralytics': ('permits_use', 'GNU AGPL v3'),
    'IDEA-Research/GroundingDINO': ('permits_use', 'Apache License 2.0'),
    'niki-amini-naieni/CountGD': ('permits_use', 'MIT License'),
    'Mengqi-Lei/count-anything': ('permits_use', 'Apache License 2.0'),
    'rolpotamias/WiLoR': ('restricted', 'CC BY-NC-ND (WiLoR models); requires the separately licensed MANO model'),
}
WILOR_QUOTE = ('WiLoR models fall under the [CC-BY-NC--ND License](./license.txt). This repository depends also on '
               '[Ultralytics library](https://github.com/ultralytics/ultralytics) and [MANO Model]'
               '(https://mano.is.tue.mpg.de/license.html), which are fall under their own licenses.')


def entries(kind):
    for path in sorted((CACHE / 'entries').glob('*.json')):
        value = json.loads(path.read_text())
        if value['payload']['kind'] == kind:
            yield value


def license_document(repo):
    for name in ('LICENSE', 'LICENSE.md', 'LICENSE.txt'):
        url = f"https://raw.githubusercontent.com/{repo['repo_id']}/{repo['revision']}/{name}"
        try:
            raw = urllib.request.urlopen(url, timeout=30).read()
        except Exception:
            continue
        digest = hashlib.sha256(raw).hexdigest()
        content = raw.decode('utf-8')
        key = 'D' + hashlib.sha256((repo['repository_id'] + ':' + name + ':' + digest).encode()).hexdigest()[:20]
        return dict(document_id=key, repository_id=repo['repository_id'], path=name,
                    url=f"{repo['url']}/blob/{repo['revision']}/{name}", sha256=digest, links=[], content=content,
                    retrieved_at=datetime.now(timezone.utc).isoformat())
    return None


def licensed(value):
    payload = {k: v for k, v in value['payload'].items() if k != 'policy_versions'}
    repo = payload['repository']; status, name = LICENSES[repo['repo_id']]
    if repo['repo_id'] == 'rolpotamias/WiLoR':
        doc = next(d for d in payload['documents'].values() if d.get('path') == 'README.md')
        quote = WILOR_QUOTE
    else:
        doc = license_document(repo)
        if doc is None: raise ValueError('No LICENSE file at the pinned revision: ' + repo['repo_id'])
        quote = ' '.join(doc['content'].split()[:40])[:600]
    if ' '.join(quote.split()) not in ' '.join(doc['content'].split()):
        raise ValueError('Quote not found verbatim: ' + repo['repo_id'])
    payload['documents'] = dict(payload['documents'], **{doc['document_id']: doc})
    payload['facts'] = dict(payload['facts'], license_status=status, license_name=name,
        license_citations=[dict(document_id=doc['document_id'], quote=quote,
                                supports=f'License terms of {repo["repo_id"]} at the pinned revision.')])
    payload['evidence_at'] = payload.get('evidence_at') or value['published_at']
    return payload


def overlay_block():
    """Self-contained copy of the derived-overlay rules, run when the adapter exits."""
    constants = '\n'.join(f'{name} = re.compile({getattr(po, name).pattern!r}, re.I)'
                          for name in ('SKIP', 'BOX', 'KEYPOINTS', 'LINE', 'POINT', 'CANDIDATE'))
    constants += f'\nLABEL_KEYS = {po.LABEL_KEYS!r}\nSCORE_KEYS = {po.SCORE_KEYS!r}\nCOCO17_EDGES = {po.COCO17_EDGES!r}'
    functions = '\n\n'.join(inspect.getsource(f) for f in (po._num, po._pair, po._meta, po.derive_overlay))
    body = f'''import atexit, json, math, os, re, sys
{constants}

{functions}

def _frame_size(video):
    try:
        import cv2
        capture = cv2.VideoCapture(video)
        size = int(capture.get(3)), int(capture.get(4)); capture.release()
        if size[0] > 0 and size[1] > 0: return size
    except Exception:
        pass
    return 10**9, 10**9

def _finish():
    try:
        argv = sys.argv
        value = lambda flag: next((a.split('=', 1)[1] for a in argv if a.startswith(flag + '=')),
                                  argv[argv.index(flag) + 1] if flag in argv else None)
        output, video = value('--output'), value('--video')
        if not output or not os.path.isfile(output): return
        with open(output) as stream: predictions = json.load(stream)
        width, height = _frame_size(video) if video else (10**9, 10**9)
        for record in predictions.get('records', []):
            if record.get('status') == 'ok' and 'overlay' not in record:
                items = derive_overlay(record.get('data') or {{}}, width, height)[0]
                for item in items:
                    if 'track' in item and len(str(item['track'])) > 40: item['track'] = str(item['track'])[:40]
                record['overlay'] = items
        temporary = output + '.overlay.tmp'
        with open(temporary, 'w') as stream: json.dump(predictions, stream)
        os.replace(temporary, output)
    except Exception as exc:
        print('overlay post-processing failed: ' + repr(exc), file=sys.stderr)

atexit.register(_finish)'''
    return ('\n# --- Added 2026-10-28: prediction contract 2 overlay. When the adapter exits, each ok\n'
            '# record of predictions.json gets "overlay" items drawn from its coordinate fields. ---\n'
            'def _vr_register_overlay():\n' + textwrap.indent(body, '    ') + '\n\n_vr_register_overlay()\n'
            '# --- end overlay block ---\n')


def with_overlay(code):
    tree = ast.parse(code)
    head = [n for n in tree.body[:3] if (isinstance(n, ast.Expr) and isinstance(getattr(n, 'value', None), ast.Constant))
            or (isinstance(n, ast.ImportFrom) and n.module == '__future__')]
    cut = max((n.end_lineno for n in head), default=0)
    lines = code.splitlines(keepends=True)
    return ''.join(lines[:cut]) + overlay_block() + ''.join(lines[cut:])


_BUILDS = None


def original_output(adapter_sha256):
    """A saved output of this exact adapter (matched by the hash in its build manifest), with its video."""
    global _BUILDS
    if _BUILDS is None:
        _BUILDS = {}
        for manifest in glob.glob(str(ROOT / 'scripts/evaluation/results/model_inference/*/traces/*/workspace/model_builder_results/*/build_manifest.json')):
            try:
                key = json.loads(Path(manifest).read_text()).get('adapter_sha256')
            except (OSError, ValueError):
                continue
            predictions = Path(manifest).with_name('predictions.json')
            if key and predictions.is_file() and (Path(manifest).parents[2] / 'input.mp4').is_file():
                _BUILDS.setdefault(key, predictions)
    return _BUILDS.get(adapter_sha256)


def test_block(code, predictions, video):
    """Run only the inserted block (plus a copy of the original output) as a script; validate."""
    block = code[code.index('# --- Added 2026-10-28'):code.index('# --- end overlay block ---')]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'predictions.json'
        script = Path(tmp) / 'adapter_block.py'
        script.write_text(block + f'\nimport shutil\nshutil.copy({str(predictions)!r}, {str(out)!r})\n')
        subprocess.run([str(ROOT / 'tools/video_mcp_v2/.venv/bin/python'), str(script), '--video', str(video),
                        '--output', str(out)], check=True, capture_output=True, timeout=600)
        value = json.loads(out.read_text())
    frames = [r['frame_index'] for r in value['records']]
    step = frames[1] - frames[0] if len(frames) > 1 else 1
    validate_predictions(value, dict(prediction_contract=2, start_frame=frames[0], end_frame=frames[-1], frame_step=step))
    return sum(len(r.get('overlay', [])) for r in value['records']), len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    library = Library(CACHE)
    plans = []
    for value in entries('research'):
        if value['payload']['repository']['repo_id'] in LICENSES:
            payload = licensed(value)
            plans.append((value, payload, 'manual_license_label'))
            print('license ', payload['repository']['repo_id'], payload['repository']['revision'][:10], '->',
                  payload['facts']['license_status'], '|', payload['facts']['license_name'])
    for value in entries('integration'):
        payload = {k: v for k, v in value['payload'].items() if k != 'policy_versions'}
        recipe = dict(payload['recipe'])
        if '# --- Added 2026-10-28' in recipe['adapter_code']:
            continue
        recipe['adapter_code'] = with_overlay(recipe['adapter_code'])
        compile(recipe['adapter_code'], 'adapter.py', 'exec')
        recipe['adapter_sha256'] = hashlib.sha256(recipe['adapter_code'].encode()).hexdigest()
        source = original_output(value['payload']['recipe']['adapter_sha256'])
        if source is None:
            print('SKIPPED ', payload['repository']['repo_id'], '|', payload['checkpoint'][:50],
                  '| no saved output of this adapter to test the overlay block on')
            continue
        video = source.parents[2] / 'input.mp4'
        drawn, records = test_block(recipe['adapter_code'], source, video)
        payload['recipe'] = recipe
        payload['note'] = (payload.get('note', '') + ' Oct 28: overlay block added for prediction contract 2 '
                           '(tested on this recipe\'s original output; the model code was not re-executed).').strip()
        payload['evidence_at'] = payload.get('evidence_at') or value['published_at']
        plans.append((value, payload, 'overlay_recipe_update'))
        print('overlay ', payload['repository']['repo_id'], '|', payload['checkpoint'][:50], f'| {drawn} items on {records} records')
    if not args.apply:
        print(f'Dry run: {len(plans)} entries would be republished. Use --apply.')
        return
    for value, payload, stage in plans:
        library.publish(payload, dict(stage=stage, source_entry_id=value['entry_id'],
                                      original_publication=value['publication']), supersedes=[value['entry_id']])
    print(f'Republished {len(plans)} entries.')


if __name__ == '__main__':
    main()
