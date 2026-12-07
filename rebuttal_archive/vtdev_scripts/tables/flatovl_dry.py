"""Dry construction of native.py --v5 --observation overlay --tools models --agent gemini: parses the real command line
through native.main, runs the real _prepare (run.json into a scratch runs folder; vt index build skipped), stops before
any vt server or CLI starts, then assembles the agent prompt as _run_one does (overview replaced by a placeholder) and
the bwrap sandbox command. No network, no model, no CLI."""
import json
import os
import subprocess
import sys
from pathlib import Path

H = Path('/mnt/video/vr_native_flatovl/harness')
sys.path.insert(0, str(H))
os.environ.setdefault('MODEL_PROXY_API_KEY', 'dry-run-not-a-key')   # native.main only checks that one is set
os.environ['VT_SANDBOX_HIDE'] = '/mnt/video/dsh_home:/mnt/video/vtdev'        # as the launcher (abridged)
import native  # noqa: E402
rv = native.rv

captured = {}
real_prepare, real_run = native._prepare, subprocess.run


class Stop(Exception):
    pass


def prepare(base, spec):
    def run(cmd, *a, **k):                        # skip only `vt index build` (subprocess is one shared module)
        if isinstance(cmd, list) and cmd[1:3] == ['index', 'build']:
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, *a, **k)
    native.subprocess.run = run
    try:
        r = real_prepare(base, spec)
    finally:
        native.subprocess.run = real_run
    captured['r'] = r
    raise Stop


native._prepare = prepare
sys.argv = ['native.py', '--observation', 'overlay', '--tools', 'models', '--v5', '--no-check', '--agent', 'gemini',
            '--model', 'gemini-4-argon', '--name', 'dry_flatovl', '--runs', '/tmp/claude-1000/flatovl_test/runs',
            '--index', '1', '--timeout', '0']
try:
    native.main()
except Stop:
    pass
r = captured['r']
args = r.args
print('bin_dirs:', [str(d) for d in args.bin_dirs])
print('rv.TOOLS:', rv.TOOLS, '| VT_OBSERVATION:', os.environ.get('VT_OBSERVATION'),
      '| VT_FLAT_PRIVATE:', os.environ.get('VT_FLAT_PRIVATE'))
run = json.load(open(r.out_dir / 'run.json'))
print('run.json observation/tools/v5/no_check:', run['observation'], run['tools'], run['v5'], run['no_check'])
print('run.json sandbox_hide:', run['sandbox_hide'])
# the prompt as _run_one builds it (Video-Index item 1, Gemini CLI)
q = r.questions[0]
(system, user, schema) = native.lb_prompts('gemini', args.items[1])
ov = rv.prepare_overview.__doc__ and '<overview text: built per question by run_eval.prepare_overview (needs the vt GPU passes)>'
prompt = user + '\n\n' + (native.V5_NOTE_TOOLS if args.tools == 'models' else native.V5_NOTE) + '\n\n' + \
    args.vt_paragraph + '\n\n' + ov
print('\n================ PROMPT (Gemini CLI, q1) ================\n' + prompt + '\n================ END PROMPT')
print('system prompt:', system)
# the sandbox around the agent's commands
ws = r.out_dir / 'work' / 'q0001'
ws.mkdir(parents=True, exist_ok=True)
cmd = rv.sandbox_cmd(['true'], ws, args, args.dsh_home)
hidden = [cmd[i + 1] for i, a in enumerate(cmd) if a == '--tmpfs']
print('\nsandbox hides (tmpfs):')
for h in hidden:
    print('  ', h)
need = [str(H / 'vtools'), str((H / '.venv').resolve()), str((H / '.venv').resolve().parent / 'vtools'),
        str(H / '.flat_private'), '/mnt/video/vr_native', '/mnt/video/vr_native_tools', '/mnt/video/vr_ablation',
        '/mnt/video/vr_ablation_tools', '/mnt/video/vr_native_ovl']
print('required hides missing:', [n for n in need if n not in hidden])
# the planner gets no flat tools
print('planner bin_dirs:', [str(d) for d in args.bin_dirs
                            if d not in (rv.HERE / 'bin', rv.HERE / 'bin_sealed', rv.HERE / 'bin_tools')])
