#!/usr/bin/env python3
"""Video-Index with the leaderboard's own agent CLIs (Claude Code 2.1.300, Codex 0.154.0, Gemini CLI 0.57 / 0.64),
bare or with v5 added. Models are served through Kaggle's model proxy.

Bare = the leaderboard protocol: the CLI, its flags (reasoning effort max for Claude and OpenAI models), its tools and
the leaderboard's prompt for that question, one attempt, 3600 s. Only the paths differ (our workspace, our local
Whisper models), and every agent runs in run_eval's bubblewrap sandbox (answers, datasets, runs, secrets hidden).

--v5 adds exactly what v5 adds to dsh in run_eval.py (--vtools --overview --origins --reconcile --speech-overview):
`vt` on PATH with the v5 tools paragraph, the prepared ./overview/ (same cached passes as the DeepSeek v5 run), and
the check turn (the CLI's own session resumed with every vt measurement it got and the prepared close-ups it did not
open). The overview, vt servers, sandbox, digest and check-turn text are run_eval's own functions, unchanged.

  python native.py --agent claude --model claude-haiku-5-5 --name vi144_native_haiku55_v5 --v5 --index 1 --index 2
  python native.py --agent codex --model gpt-6.1-sol --name vi144_native_gpt61sol_bare --all
Rerunning the same --name resumes (finished questions are skipped; errored ones are retried).
"""
import argparse
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import time
from pathlib import Path

import run_eval as rv

REPO = rv.HERE.parent                                   # paths relative to the repository (harness/download.sh fills datasets/)
DATASETS = Path(os.environ.get('VT_DATASETS', REPO / 'datasets'))   # config.yaml paths.datasets
DATASET = DATASETS / 'video_index_v1_1'
VSTAT = DATASETS / 'vstat'
HSS = DATASETS / 'hss'
SAMPLES = REPO / 'scripts' / 'evaluation' / 'frozen_samples'
# 2026-11-16 (user decision): Gemini CLI questions whose request grew past the Kaggle proxy's 100 MiB limit (the CLI
# resends the whole history, images included, every turn) fail with "fetch failed" inside streamWithRetries, or the CLI
# runs out of memory first (Node heap OOM, exit 134; "Invalid string length"). They count as no answer, a cost of the
# harness, and a resume does not retry them (NATIVE_RETRY_OVERSIZE=1 retries them anyway).
OVERSIZE = re.compile(r'streamWithRetries|reamWithRetries|exit 134|Invalid string length|input token count exceeds')   # 2026-12-06: + Gemini context overflow (user ruling: wrong, not rerun)


def key_rejected(out_dir, index):
    """True when the question failed because the proxy rejected the key (HTTP 401, e.g. an expired Kaggle key): those
    are retried on resume even though the CLI reports them through the same retry path as oversized requests."""
    for f in (out_dir / 'traces' / f'q{int(index):04d}').glob('stderr*.txt'):
        t = f.read_text(errors='replace')
        if any(k in t for k in ('status: 401', 'status: 403', '"code":401', '"code":403', 'Authorization', 'PERMISSION_DENIED')):
            return True
    return False
# Leaderboard prompts extracted from Video-Index's trace archives, and the pinned agent CLIs; harness/install_native.sh
# puts them here. datasets/ is hidden from agents by the sandbox.
LB_PROMPTS = Path(os.environ.get('VT_LB_PROMPTS', DATASETS / 'lbprompts'))
CLI_ROOT = Path(os.environ.get('VT_NATIVE_CLI', REPO / 'native_cli'))
PROXY = os.environ.get('MODEL_PROXY_URL', 'https://mp-staging.kaggle.net/models').rstrip('/')
HF_HOME = Path(os.environ.get('HF_HOME', rv.HOME / '.cache' / 'huggingface'))
WHISPER = {n: next((HF_HOME / 'hub' / f'models--Systran--faster-whisper-{n}' / 'snapshots').glob('*'))
           for n in ('large-v3', 'small')}
LB_WHISPER = ('<lab>/models/faster-whisper/large-v3', '<lab>/models/faster-whisper/small')
# The leaderboard trace each CLI's prompts are taken from (prompts are the same for every model of a CLI).
LB_REF = {'claude': 'claude-opus-5-5', 'gemini': 'gemini-4-argon', 'codex': 'gpt-6-astra'}
VIDEO_PATH = {'claude': 'video.mp4', 'gemini': 'video.mp4', 'codex': 'input/video.mp4'}
V5_NOTE = ('Also available for this question (in addition to the tools above): the `vt` command, which writes its '
           'images to ./vt_out/, and evidence prepared before you started in ./overview/.')
V5_NOTE_NO_OVERVIEW = ('Also available for this question (in addition to the tools above): the `vt` command, '
                       'which writes its images to ./vt_out/.')
# --tools models (tool-menu ablation): the same notes, naming the flat model commands instead of `vt`. Text mode (as
# native-tools, Sol): their outputs are files; overlay mode (as native-flatovl, Argon): images.
V5_NOTE_TOOLS = {'json': ('Also available for this question (in addition to the tools above): one shell command per '
                          'vision model (listed below), which write their files to ./vt_out/, and evidence prepared '
                          'before you started in ./overview/.'),
                 'overlay': ('Also available for this question (in addition to the tools above): one shell command per '
                             'vision model (listed below), which write their images to ./vt_out/, and evidence prepared '
                             'before you started in ./overview/.')}
V5_NOTE_NO_OVERVIEW_TOOLS = {'json': ('Also available for this question (in addition to the tools above): one shell '
                                      'command per vision model (listed below), which write their files to ./vt_out/.'),
                             'overlay': ('Also available for this question (in addition to the tools above): one shell '
                                         'command per vision model (listed below), which write their images to '
                                         './vt_out/.')}


def answer_again(agent, key='answer_letter'):
    """The leaderboard's closing instruction of each CLI, for the answer key of the question (answer_letter on
    Video-Index; answer_number for VSTAT numeric questions)."""
    slot = {'answer_letter': '<letter>', 'answer_number': '<number>'}.get(key, '<answer>')
    return {
        'claude': f'Then return the required JSON {key} and a brief reason.',
        'codex': f'Then return the required JSON {key} and a brief reason.',
        'gemini': ('Then write your final answer with write_file to scratch/answer.json as exactly one JSON object '
                   f'{{"{key}": "{slot}", "reason": "<brief reason>"}}, and repeat that JSON object as the last '
                   'line of your final message.'),
    }[agent]


ANSWER_AGAIN = {a: answer_again(a) for a in ('claude', 'codex', 'gemini')}
GEMINI_ROUTE = os.environ.get('NATIVE_GEMINI_ROUTE', 'kaggle')   # 'openrouter' (2026-12-05): Gemini CLI + screening via OpenRouter's Gemini-format API
GEMINI_BASE = {'openrouter': 'https://openrouter.ai/api',
               # 'vertex' (2026-12-05): local relay runs/_vertex_relay.py -> Vertex AI (service-account token added by the relay)
               'vertex': os.environ.get('VERTEX_RELAY', 'http://127.0.0.1:47900')}.get(GEMINI_ROUTE, PROXY + '/genai')
VERTEX_DUMMY_KEY = 'vertex-relay'   # the relay ignores client keys; no credential in the agent's environment
CODEX_ROUTE = os.environ.get('NATIVE_CODEX_ROUTE', 'kaggle')   # 'openrouter': Codex models through OpenRouter
CODEX_FEATURES_ON = ['shell_tool', 'unified_exec', 'view_image', 'skip_host_skill_discovery']
CODEX_FEATURES_OFF = ['apps', 'plugins', 'hooks', 'multi_agent', 'browser_use', 'browser_use_external', 'computer_use',
                      'image_generation', 'skill_search', 'memories', 'goals', 'sleep_tool', 'remote_plugin',
                      'tool_suggest', 'in_app_browser', 'multi_agent_v2', 'shell_snapshot', 'code_mode',
                      'code_mode_host']
GEMINI_POLICY = """# No web access (the leaderboard rule: no web search, web fetch or downloads).
[[rule]]
toolName = "google_web_search"
decision = "deny"
priority = 900

[[rule]]
toolName = "web_fetch"
decision = "deny"
priority = 900
"""


def gemini_screen_overview(workspace, key, trace, workers=8):
    """Gemini only: Google's input filter rejects some overview images as PROHIBITED_CONTENT (a false positive on
    full sweep pages of ordinary frames, 2026-11-13). Once such an image is in a Gemini CLI session, every later request
    is rejected and the agent can never answer. Before the agent starts, send each overview image alone through the
    proxy; split any rejected image into halves (along its longer side, recursively, at most 3 levels) until each part
    passes. The parts replace the image (same frames, smaller pages). Logged to <trace>/overview_screen.json."""
    import base64
    import io
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    def blocked(img):
        b = io.BytesIO()
        img.convert('RGB').save(b, 'JPEG', quality=90)
        body = {'contents': [{'role': 'user', 'parts': [{'text': 'Describe this image in one short sentence.'},
                {'inlineData': {'mimeType': 'image/jpeg', 'data': base64.b64encode(b.getvalue()).decode()}}]}],
                'generationConfig': {'maxOutputTokens': 16}}
        # VT_SCREEN_MODEL (2026-11-25): gemini-3.8-flash stopped answering through the proxy; the agent's own model screens
        # instead (splits are rare: 4 of 19,592 images in Argon's held-out text run)
        req = urllib.request.Request(GEMINI_BASE + f'/v1beta/models/{os.environ.get("VT_SCREEN_MODEL", "gemini-3.8-flash")}:generateContent',
                                     data=json.dumps(body).encode(),
                                     headers={'x-goog-api-key': key, 'content-type': 'application/json'})
        for attempt in range(3):
            try:
                r = json.load(urllib.request.urlopen(req, timeout=120))
                return bool((r.get('promptFeedback') or {}).get('blockReason'))
            except Exception:
                time.sleep(3)
        return False                                   # cannot tell: leave the image as it is

    def parts(img, depth):
        if depth >= 3 or not blocked(img):
            return [img]
        w, h = img.size
        halves = ([img.crop((0, 0, w // 2, h)), img.crop((w // 2, 0, w, h))] if w >= h else
                  [img.crop((0, 0, w, h // 2)), img.crop((0, h // 2, w, h))])
        return [p for half in halves for p in parts(half, depth + 1)]

    files = [f for f in (workspace / 'overview').rglob('*') if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    log = {}

    def one(f):
        img = Image.open(f)
        img.load()
        ps = parts(img, 0)
        if len(ps) > 1:
            names = []
            for k, p in enumerate(ps):
                out = f.with_name(f'{f.stem}_part{k + 1}{f.suffix}')
                p.save(out)
                names.append(out.name)
            f.unlink()
            log[str(f.relative_to(workspace))] = names
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, files))
    (trace / 'overview_screen.json').write_text(json.dumps(dict(checked=len(files), split=log), indent=1))
    return log


def lb_dir(item_id):
    return item_id.replace('^', '_')


def lb_prompts(agent, item_id):
    """(system prompt or None, user prompt, schema) exactly as the leaderboard gave them, with our Whisper paths."""
    d = LB_PROMPTS / LB_REF[agent] / lb_dir(item_id)
    cmd = json.load(open(d / 'command.json'))
    user = (d / 'prompt.txt').read_text()
    claude_dir = LB_PROMPTS / LB_REF['claude'] / lb_dir(item_id)
    schema = (claude_dir / 'schema.json').read_text()
    system = None
    if agent == 'claude':
        system = cmd[cmd.index('--system-prompt') + 1]
    elif agent == 'codex':
        # The leaderboard's Codex instructions file is not in its traces: the Claude system prompt, with Codex's
        # video path and tool names.
        c = json.load(open(claude_dir / 'command.json'))
        system = (c[c.index('--system-prompt') + 1]
                  .replace('using the video file video.mp4 in the working directory',
                           'using the video file input/video.mp4 in the working directory')
                  .replace('Use only video.mp4 and', 'Use only input/video.mp4 and')
                  .replace('Tools: Bash, and Read for viewing images.', 'Tools: the shell, and view_image for viewing images.'))
    fix = lambda s: s.replace(LB_WHISPER[0], str(WHISPER['large-v3'])).replace(LB_WHISPER[1], str(WHISPER['small']))
    return (fix(system) if system else None), fix(user), schema


def video_line(path, shown_as):
    """The leaderboard's description line of the video (same wording; values from ffprobe)."""
    p = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
                                  capture_output=True, text=True).stdout or '{}')
    v = next((s for s in p.get('streams', []) if s.get('codec_type') == 'video'), {})
    a = next((s for s in p.get('streams', []) if s.get('codec_type') == 'audio'), None)
    num, den = (v.get('avg_frame_rate') or '0/1').split('/')
    fps = float(num) / float(den or 1) if float(den or 1) else 0
    fps_s = f'{fps:.0f}' if abs(fps - round(fps)) < 0.01 else f'{fps:.2f}'
    audio = f"audio track {a.get('codec_name')} {a.get('sample_rate')} Hz" if a else 'no audio track'
    dur = float(p.get('format', {}).get('duration', 0))
    return (f"The video is the local file {shown_as} (original source video: duration {dur:.1f} s, "
            f"{v.get('width')}x{v.get('height')}, {fps_s} fps, {audio}). Only this video is available.")


def vstat_prompts(agent, q, video):
    """(system, user, schema, answer key) for a VSTAT question in the leaderboard's format: the leaderboard's own system
    prompt (Claude; Codex as on Video-Index) or preamble (Gemini), taken from a Video-Index item and changed only where
    the question type differs (multiple choice: one letter; numeric: one number, JSON key answer_number)."""
    ref = sorted(p.name for p in (LB_PROMPTS / LB_REF['claude']).iterdir())[0]
    kind = 'mcq' if q['answer_type'] == 'mcq' else 'open' if q['answer_type'] == 'open' else 'numeric'
    numeric = kind != 'mcq'
    key = {'mcq': 'answer_letter', 'numeric': 'answer_number', 'open': 'answer_text'}[kind]
    question = q['question']
    if not numeric and '(A)' not in question:
        question += '\n\n' + '\n'.join(f'({chr(65 + i)}) {c}' for i, c in enumerate(q['choices']))
    letters = sorted(set(re.findall(r'^\(([A-Z])\)', question, re.M))) if not numeric else []
    shown = './' + VIDEO_PATH[agent] if agent != 'codex' else VIDEO_PATH[agent]
    ending = {'numeric': ' Inspect it however you choose, then answer with a single number.',
              'open': (' Inspect it however you choose, then answer in a few sentences, stating your conclusion and '
                       'the visual evidence for it.'),
              'mcq': f" Inspect it however you choose, then answer with one letter from {', '.join(letters)}."}[kind]
    task = question + '\n\n' + video_line(video, shown) + ending

    def adapt(s):
        s = s.replace('Answer the supplied multiple-choice question', 'Answer the supplied question')
        if numeric:
            slot = '<number>' if kind == 'numeric' else '<answer>'
            s = (s.replace('Return the required JSON answer_letter and a brief reason.',
                           f'Return the required JSON {key} and a brief reason.')
                 .replace('{"answer_letter": "<letter>", "reason": "<brief reason>"}',
                          f'{{"{key}": "{slot}", "reason": "<brief reason>"}}'))
        return s
    system, user_ref, _ = lb_prompts(agent, ref)
    if agent == 'gemini':
        preamble = user_ref.split('\n\n')[0]               # the leaderboard's Gemini instructions paragraph
        system, user = None, adapt(preamble) + '\n\n' + task
    else:
        system, user = adapt(system), task
    props = ({'answer_number': {'type': 'number'}} if kind == 'numeric' else
             {'answer_text': {'type': 'string', 'minLength': 1, 'maxLength': 4000}} if kind == 'open' else
             {'answer_letter': {'type': 'string', 'enum': letters}})
    props['reason'] = {'type': 'string', 'minLength': 1, 'maxLength': 1600}
    schema = json.dumps({'type': 'object', 'additionalProperties': False, 'properties': props,
                         'required': [key, 'reason']}, indent=1)
    return system, user, schema, key


def item_ids():
    """Our question index (1-based, run_eval order) -> Video-Index item_id."""
    return {v: k for k, v in json.load(open(DATASET / 'index_map.json')).items()}


# ---------------------------------------------------------------------------------------------------------------------
# One call of a CLI


def cli_env(args, workspace, gpu):
    """The environment of the CLI process (and of its shell tool): run_eval's agent env, with a per-call home."""
    env = rv.agent_env(args, Path(os.environ.get('VT_DSH_HOME', rv.HOME / '.dsh_home')), args.bin_dirs, gpu)
    home = workspace / '_home'
    home.mkdir(exist_ok=True)
    key = env.get('MODEL_PROXY_API_KEY')
    env.update(HOME=str(home), HF_HOME=str(HF_HOME), HF_HUB_OFFLINE='1', NO_COLOR='1',
               VT_CACHE=str(rv.HOME / '.cache' / 'vtools' / 'index'),
               VT_EMBED_CACHE=str(rv.HOME / '.cache' / 'vtools' / 'embed'))
    for k in ('ANTHROPIC_API_KEY', 'ANTHROPIC_BASE_URL', 'ANTHROPIC_AUTH_TOKEN', 'OPENAI_API_KEY', 'GEMINI_API_KEY',
              'GOOGLE_API_KEY', 'CODEX_HOME', 'CLAUDE_CONFIG_DIR'):
        env.pop(k, None)
    # No secrets in the agent's environment (2026-11-14: a Gemini agent ran `env` and its trace recorded the DeepSeek
    # and proxy keys). Only the one credential the CLI itself needs is added back below.
    for k in [k for k in env if re.search(r'KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL', k, re.I)]:
        env.pop(k)
    if args.agent == 'claude':
        (workspace / '_cfg').mkdir(exist_ok=True)
        # No arbitrary inner limits (the user, 2026-11-13; time is graded later under the 3600 s rule): a shell command
        # may run up to an hour (default 2 min, max 10 min) and a model response may take up to an hour (default 10 min).
        env.update(BASH_DEFAULT_TIMEOUT_MS='3600000', BASH_MAX_TIMEOUT_MS='3600000', API_TIMEOUT_MS='3600000')
        if args.first_party:
            # Route test: Anthropic directly, signed in with a copy of this machine's Claude Code login (the user's
            # subscription), instead of the Kaggle proxy. The copy lives in this call's _cfg and is deleted with the
            # workspace; traces never copy _cfg.
            cred = workspace / '_cfg' / '.credentials.json'
            shutil.copy2(rv.HOME / '.claude' / '.credentials.json', cred)
            cred.chmod(0o600)
            env.update(CLAUDE_CONFIG_DIR=str(workspace / '_cfg'), DISABLE_AUTOUPDATER='1',
                       **({} if os.environ.get('NATIVE_CC_ANALYTICS') == '1' else {'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1'}))
        else:
            env.update(CLAUDE_CONFIG_DIR=str(workspace / '_cfg'), ANTHROPIC_BASE_URL=PROXY + '/anthropic',
                       ANTHROPIC_AUTH_TOKEN=key, DISABLE_AUTOUPDATER='1', **({} if os.environ.get('NATIVE_CC_ANALYTICS') == '1' else {'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1'}))
    elif args.agent == 'codex':
        env.update(CODEX_HOME=str(home / '.codex'), KAGGLE_PROXY_KEY=key)
        if CODEX_ROUTE == 'openrouter':      # the key reaches the Codex process only (its shell inherits nothing)
            env['OPENROUTER_API_KEY'] = os.environ['OPENROUTER_API_KEY']
        if args.openai_direct:               # the user's own OpenAI key, Codex process only (shell inherits nothing)
            env['OPENAI_DIRECT_KEY'] = os.environ['OPENAI_API_KEY']
        (home / '.codex').mkdir(exist_ok=True)
    else:
        g = home / '.gemini'
        (g / 'policies').mkdir(parents=True, exist_ok=True)
        # Gemini CLI compresses long histories with a helper model (for models it does not know, the
        # "chat-compression-default" alias -> gemini-3-pro-preview -> gemini-3.1-pro-preview-customtools), which the
        # proxy does not serve: compression then fails (404) and the turn ends with no answer. Compress with the run's
        # own model instead.
        helper = {'modelConfig': {'model': args.model}}
        aliases = {a: helper for a in ('chat-compression-default', 'chat-compression-3-pro', 'chat-compression-3-flash',
                                       'agent-history-provider-summarizer')}
        (g / 'settings.json').write_text(json.dumps({'security': {'auth': {'selectedType': 'gemini-api-key'}},
                                                     'privacy': {'usageStatisticsEnabled': False},
                                                     'modelConfigs': {'customAliases': aliases},
                                                     # no arbitrary inner limit: a shell command may stay silent for
                                                     # an hour (default 300 s kills long Whisper/OCR runs)
                                                     'tools': {'shell': {'inactivityTimeout': 3600}},
                                                     # debugging only (NATIVE_GEMINI_TELEMETRY=1): log every API
                                                     # request/response, with finish and block reasons, to a local file
                                                     **({'telemetry': {'enabled': True, 'target': 'local',
                                                                       'outfile': str(home / 'telemetry.jsonl'),
                                                                       'logPrompts': False}}
                                                        if os.environ.get('NATIVE_GEMINI_TELEMETRY') == '1' else {})}))
        # Compression threshold: Gemini CLI's default (0.5), as on the leaderboard (the user, 2026-11-13). Image-heavy
        # v5 histories can pass the real 1,048,576-token limit first (HTTP 400, no answer): counted as v5's cost.
        (g / 'policies' / 'benchcheck.toml').write_text(GEMINI_POLICY)
        env.update(GEMINI_API_KEY=os.environ['OPENROUTER_API_KEY'] if GEMINI_ROUTE == 'openrouter' else
                   VERTEX_DUMMY_KEY if GEMINI_ROUTE == 'vertex' else key,
                   GOOGLE_GEMINI_BASE_URL=GEMINI_BASE, GEMINI_CLI_TRUST_WORKSPACE='true',
                   GEMINI_CLI_NO_RELAUNCH='true', TMPDIR='/tmp',
                   # Node heap 12 GB (default ~4 GB; the leaderboard's GEMINI_CLI_NO_RELAUNCH also stops the CLI from
                   # relaunching itself with a larger heap). Image-heavy v5 histories crashed the CLI with "JavaScript
                   # heap out of memory" (exit 134). A resource setting, chosen by the user on 2026-11-13: the extra
                   # tool use needs more memory.
                   NODE_OPTIONS='--max-old-space-size=12288')
    return env


def gemini_cli_ver(model):
    """Leaderboard versions: 0.64 for 3.6/3.8 Flash, else 0.57. NATIVE_GEMINI_CLI=064|057 overrides (models not on the
    leaderboard, e.g. Gemini 4 Hydrogen, which stops mid-task under 0.57)."""
    v = os.environ.get('NATIVE_GEMINI_CLI')
    if v in ('064', '057'):
        return v
    return '064' if model in ('gemini-3.8-flash', 'gemini-3.6-flash') else '057'


def cli_cmd(args, workspace, system, schema, resume=None):
    """The leaderboard command line for this CLI (prompt passed separately: argv for Claude/Gemini, stdin for Codex)."""
    if args.agent == 'claude':
        c = [str(CLI_ROOT / 'claude' / 'node_modules' / '.bin' / 'claude'), '-p', '--model', args.model,
             '--effort', 'max', '--output-format', 'stream-json', '--verbose', '--setting-sources', '',
             '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}', '--tools', 'Bash,Read',
             '--allowedTools', 'Bash,Read', '--permission-mode', 'dontAsk', '--disable-slash-commands',
             '--json-schema', schema, '--system-prompt', system]
        # The leaderboard ran with --no-session-persistence; the check turn needs the session, so bare keeps that
        # flag and v5 keeps the session (the session file is not visible to the model).
        if not args.v5:
            c.append('--no-session-persistence')
        if resume:
            c += ['--resume', resume]
        return c
    if args.agent == 'codex':
        cfg = workspace / '_home' / 'config'
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / 'schema.json').write_text(schema)
        (cfg / 'instructions.txt').write_text(system)
        state = workspace / '_home' / 'state'
        (state / 'logs').mkdir(parents=True, exist_ok=True)
        path = ':'.join([str(p) for p in args.bin_dirs] + [str(CLI_ROOT / 'codex' / 'node_modules' / '.bin'),
                                                           '/usr/bin', '/bin'])
        envset = dict(PATH=path, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(workspace / 'scratch'),
                      XDG_CACHE_HOME=str(state / 'cache'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', HF_HOME=str(HF_HOME), HF_HUB_OFFLINE='1',
                      VT_CACHE=str(rv.HOME / '.cache' / 'vtools' / 'index'),
                      VT_EMBED_CACHE=str(rv.HOME / '.cache' / 'vtools' / 'embed'))
        for k in ('VT_SERVER', 'CUDA_VISIBLE_DEVICES'):
            if args.call_env.get(k):
                envset[k] = args.call_env[k]
        toml = lambda d: '{' + ','.join(f'{k}={json.dumps(v)}' for k, v in d.items()) + '}'
        if args.openai_direct:
            # 2026-12-05: OpenAI's API directly with the user's own key; same model id and catalog as the Kaggle route
            model_id, provider = args.model, ('model_providers.kaggle={name="OpenAI API",base_url='
                                 '"https://api.openai.com/v1",env_key="OPENAI_DIRECT_KEY",wire_api="responses",'
                                 'stream_idle_timeout_ms=3600000,request_max_retries=100,stream_max_retries=100}')
            catalog = CLI_ROOT / 'codex_catalog.json'
        elif CODEX_ROUTE == 'openrouter':
            # same model and settings through OpenRouter (2026-11-25, Kaggle key expired): OpenRouter's model id, and a
            # catalog whose entry for that id is the gpt-6.1-sol entry unchanged except for its slug
            model_id, provider = 'openai/' + args.model, ('model_providers.kaggle={name="OpenRouter",base_url='
                                 '"https://openrouter.ai/api/v1",env_key="OPENROUTER_API_KEY",wire_api="responses",'
                                 'stream_idle_timeout_ms=3600000,request_max_retries=100,stream_max_retries=100}')
            catalog = CLI_ROOT / 'codex_catalog_openrouter.json'
        else:
            model_id, provider = args.model, ('model_providers.kaggle={name="Kaggle model proxy",base_url="' + PROXY +
                                 '/openapi",env_key="KAGGLE_PROXY_KEY",wire_api="responses",stream_idle_timeout_ms=3600000}')
            catalog = CLI_ROOT / 'codex_catalog.json'
        common = ['-m', model_id, '-c', 'model_reasoning_effort="max"',
                  '-c', provider,
                  '-c', 'model_provider="kaggle"', '-c', 'web_search="disabled"',
                  '-c', f'model_catalog_json="{catalog}"',
                  '-c', 'suppress_unstable_features_warning=true', '-c', 'project_doc_max_bytes=0',
                  *(['-c', f'model_instructions_file="{cfg / "instructions.txt"}"'] if system else []),  # planner: Codex default
                  '-c', f'log_dir="{state / "logs"}"', '-c', f'sqlite_home="{state}"',
                  '-c', 'shell_environment_policy.inherit="none"',
                  '-c', 'shell_environment_policy.set=' + toml(envset)]
        for f in CODEX_FEATURES_ON:
            common += ['--enable', f]
        for f in CODEX_FEATURES_OFF:
            common += ['--disable', f]
        out = (['--output-schema', str(cfg / 'schema.json')] if schema else []) + ['--output-last-message', str(state / 'final.json')]
        x = str(CLI_ROOT / 'codex' / 'node_modules' / '.bin' / 'codex')
        flags = ['--ignore-user-config', '--ignore-rules', '--strict-config', '--skip-git-repo-check', '--json']
        if not args.v5:
            flags.append('--ephemeral')            # as the leaderboard; v5 keeps the session for the check turn
        if resume:
            return [x, '-a', 'never', 'exec', 'resume', *flags, *common, '-c', 'sandbox_mode="danger-full-access"',
                    *out, resume, '-']
        return [x, '-a', 'never', 'exec', *flags, '-C', str(workspace), *common, '-s', 'danger-full-access', *out, '-']
    ver = gemini_cli_ver(args.model)
    c = [str(CLI_ROOT / f'gemini{ver}' / 'node_modules' / '.bin' / 'gemini'), '-m', args.model,
         '--approval-mode', 'yolo', '--policy', str(workspace / '_home' / '.gemini' / 'policies' / 'benchcheck.toml'),
         '-o', 'stream-json']
    if resume:
        c += ['--resume', 'latest']
    return c


def call(args, workspace, trace, tag, cmd, prompt, env, seconds):
    """Run one CLI call in the sandbox; returns (stdout, returncode)."""
    if args.agent == 'gemini':
        cmd = cmd + ['-p', prompt]
        stdin = subprocess.DEVNULL
    elif args.agent == 'claude':
        cmd = cmd + [prompt]
        stdin = subprocess.DEVNULL
    else:
        stdin = subprocess.PIPE
    full = rv.sandbox_cmd(cmd, workspace, args, args.dsh_home)
    with open(trace / f'stderr{tag}.txt', 'w') as err:
        proc = subprocess.Popen(full, cwd=workspace, env=env, stdin=stdin, stdout=subprocess.PIPE, stderr=err,
                                text=True, start_new_session=True)
        killer = threading.Timer(seconds, lambda: os.killpg(proc.pid, signal.SIGKILL)) if seconds else None
        if killer:                                  # seconds None/0: no limit (time is recorded, graded later)
            killer.start()
        try:
            out, _ = proc.communicate(prompt if stdin == subprocess.PIPE else None)
        finally:
            if killer:
                killer.cancel()
    out = out or ''
    (trace / f'stdout{tag}.jsonl').write_text(out)
    return out, proc.returncode


def events(text):
    for line in text.splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def letter_in(text, key='answer_letter'):
    """The answer (key: answer_letter, or answer_number for VSTAT numeric) of the last JSON object in text (a message
    may put words before the JSON)."""
    dec = json.JSONDecoder()
    found = None
    for m in re.finditer(r'\{', text or ''):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get(key) not in (None, ''):
            found = obj[key]
    return found


def answer_of(args, out, workspace):
    """The answer of one call (None if it gave none), and the session id to resume. The JSON key is args.answer_key
    (answer_letter on Video-Index; answer_number for VSTAT numeric questions)."""
    key = getattr(args, 'answer_key', 'answer_letter')
    has = lambda v: v not in (None, '')
    letter, sid = None, None
    if args.agent == 'claude':
        for e in events(out):
            if e.get('type') == 'system' and e.get('session_id'):
                sid = e['session_id']
            if e.get('type') == 'assistant':
                for b in e.get('message', {}).get('content', []) or []:
                    if isinstance(b, dict) and b.get('type') == 'tool_use' and b.get('name') == 'StructuredOutput':
                        v = (b.get('input') or {}).get(key)
                        letter = v if has(v) else letter
            if e.get('type') == 'result' and isinstance(e.get('structured_output'), dict):
                v = e['structured_output'].get(key)
                letter = v if has(v) else letter
    elif args.agent == 'codex':
        for e in events(out):
            if e.get('type') == 'thread.started':
                sid = e.get('thread_id')
        final = workspace / '_home' / 'state' / 'final.json'
        for text in ([final.read_text()] if final.exists() else []) + [
                e['item'].get('text', '') for e in events(out)
                if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'agent_message'][::-1]:
            letter = letter_in(text, key)
            if has(letter):
                break
    else:
        sid = 'latest'
        f = workspace / 'scratch' / 'answer.json'
        cands = [f.read_text()] if f.exists() else []
        msg = ''.join(e.get('content', '') for e in events(out) if e.get('type') == 'message'
                      and e.get('role') == 'assistant')
        cands += [msg]
        for text in cands:
            letter = letter_in(text, key)
            if has(letter):
                break
    if not has(letter):
        return None, sid
    if key == 'answer_letter':
        return (letter.strip().upper() if isinstance(letter, str) and letter.strip() else None), sid
    if isinstance(letter, float) and letter.is_integer():
        letter = int(letter)
    return str(letter).strip(), sid


def to_session(args, outs, workspace):
    """The CLI transcripts as dsh-style session lines, so run_eval's measurement_digest and unopened_evidence read
    them unchanged: every tool output as a tool/result, every image the model viewed as a read_image call."""
    lines = []
    view = lambda p: lines.append(json.dumps({'type': 'assistant/message', 'data': {'message': {'content': [
        {'type': 'tool-call', 'name': 'read_image', 'arguments': json.dumps({'file_path': p})}]}}}))
    result = lambda t: lines.append(json.dumps({'type': 'tool/result', 'data': {'message': {'content': [
        {'type': 'text', 'text': t}]}}}))
    for out in outs:
        for e in events(out):
            t = e.get('type')
            if args.agent == 'claude' and t in ('assistant', 'user'):
                for b in e.get('message', {}).get('content', []) or []:
                    if not isinstance(b, dict):
                        continue
                    if b.get('type') == 'tool_use' and b.get('name') == 'Read':
                        view(str((b.get('input') or {}).get('file_path', '')))
                    elif b.get('type') == 'tool_result':
                        c = b.get('content')
                        result(c if isinstance(c, str) else ''.join(x.get('text', '') for x in c or []
                                                                    if isinstance(x, dict)))
            elif args.agent == 'codex' and t == 'item.completed':
                it = e.get('item', {})
                if it.get('type') == 'command_execution':
                    result(it.get('aggregated_output', ''))
            elif args.agent == 'gemini':
                if t == 'tool_use' and e.get('tool_name') == 'read_file':
                    view(str((e.get('parameters') or {}).get('file_path', '')))
                elif t == 'tool_result':
                    result(str(e.get('output', '')))
    if args.agent == 'codex':
        # codex exec --json does not report view_image calls; its session rollout does
        for f in (workspace / '_home' / '.codex' / 'sessions').rglob('*.jsonl'):
            for ln in f.read_text(errors='replace').splitlines():
                if 'view_image' in ln:
                    for p in re.findall(r'\\?"path\\?"\s*:\s*\\?"([^"\\]+)', ln):
                        view(p)
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------------------------------------------------


# The plan ablation for the native CLIs (2026-12-05, as run_eval.py --plan-agent for DeepSeek): the question plan is
# written by the answering model itself, in a CLI session of its own that may watch the video (ffmpeg/Python frames,
# clips or contact sheets, opened with the CLI's file tool), with no vt and never the answer. Same PLAN_PROMPT text as
# DeepSeek's plan agent; only the tool name and the environment line are the CLI's own.
PLAN_AGENT_PROMPT = rv.PLAN_PROMPT.replace(
    'From the question text alone, reply with JSON only:',
    'You may watch the video ./{video} as much as you need first: extract frames, clips or contact sheets with '
    'ffmpeg or Python and open them with read_file. Then end your reply with the plan as JSON only, on the last '
    'lines, in this form:')
PLAN_AGENT_ENV = ('Your shell has ffmpeg and ffprobe, and python3 with OpenCV, Pillow and NumPy. Work in the current '
                  'directory; read_file opens images (JPEG/PNG).')


def _plan_from_text(text):
    """The plan JSON in a reply (the last {...} block with "things"), normalised as run_eval.question_plan does."""
    blocks = re.findall(r'\{(?:[^{}]|\{[^{}]*\})*\}', text or '', re.S)
    for b in reversed(blocks):
        try:
            j = json.loads(b)
        except ValueError:
            continue
        if not isinstance(j, dict) or 'things' not in j:
            continue
        things = []
        for t in (j.get('things') or [])[:3]:
            name = str(t.get('name', '')).strip()[:30] if isinstance(t, dict) else ''
            if name:
                things.append(dict(name=name, tracked=bool(t.get('tracked')), handled=bool(t.get('handled'))))
        return dict(things=things, **{k: str(j.get(k, '') or '').strip()[:90] for k in ('event', 'subject', 'contact')},
                    **{k: bool(j.get(k)) for k in ('read', 'motion')})
    return None


def _assistant_text(out, agent='gemini'):
    """The assistant's text in a CLI's JSON output: Gemini stream-json deltas joined; Codex agent_message items."""
    if agent == 'codex':
        return '\n'.join(e['item'].get('text', '') for e in events(out)
                         if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'agent_message')
    return ''.join(e.get('content', '') for e in events(out) if e.get('type') == 'message' and e.get('role') == 'assistant')


def _codex_sid(out):
    return next((e.get('thread_id') for e in events(out) if e.get('type') == 'thread.started'), None)


def agent_plan(q, src, args, out_dir, tag, trace, gpu):
    """The plan from a CLI session of the model that may watch the video; resumed once if it ends without the JSON;
    {} (the question-independent overview) if it still has none. Own workspace, no vt; trace in <trace>/plan/.
    Time limit: the run's --timeout (0 = none), as for the answer session (2026-12-06: was a fixed 900 s).
    Gemini CLI as in native-overlay (Argon), Codex as in native-cli (Sol)."""
    if args.agent not in ('gemini', 'codex'):
        raise NotImplementedError('--plan-agent: Gemini CLI and Codex only')
    ws, ptrace = out_dir / 'work' / (tag + '_plan'), trace / 'plan'
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    ptrace.mkdir(parents=True, exist_ok=True)
    os.link(src, ws / 'video.mp4')
    prompt = PLAN_AGENT_PROMPT.replace('{video}', 'video.mp4') + q['question'] + '\n\n' + PLAN_AGENT_ENV
    if args.agent == 'codex':                # Codex's own name for its image tool (as the answer prompt does)
        prompt = prompt.replace('read_file', 'view_image')
    (ptrace / 'prompt.txt').write_text(prompt)
    pargs = argparse.Namespace(**vars(args))
    pargs.bin_dirs = [d for d in args.bin_dirs if d not in (rv.HERE / 'bin', rv.HERE / 'bin_sealed', rv.HERE / 'bin_tools',
                                                            rv.HERE / 'bin_tools_sealed')]   # no vt / tools for the planner
    env = cli_env(pargs, ws, gpu)
    env.pop('VT_SERVER', None)
    pargs.call_env = env
    started = time.monotonic()
    left = lambda: max(120, args.timeout - (time.monotonic() - started)) if args.timeout else None
    out, _ = call(pargs, ws, ptrace, '', cli_cmd(pargs, ws, '', ''), prompt, env, left())
    plan, resumed, out2 = _plan_from_text(_assistant_text(out, args.agent)), False, None
    sid = _codex_sid(out) if args.agent == 'codex' else True
    if plan is None and sid:
        out2, _ = call(pargs, ws, ptrace, '_resume', cli_cmd(pargs, ws, '', '', resume=sid),
                       'You stopped without the plan. Reply now with the plan as JSON only, in the form given above.',
                       env, left())
        plan, resumed = _plan_from_text(_assistant_text(out2, args.agent)), True
    shutil.rmtree(ws, ignore_errors=True)
    (ptrace / 'plan.json').write_text(json.dumps(dict(plan=plan, resumed=resumed,
                                                      seconds=round(time.monotonic() - started, 1)),
                                                 ensure_ascii=False, indent=1))
    if plan is None and args.agent == 'gemini' and out2 is not None:
        # 2026-12-06 (user OK): a planner that ended on an API error (Gemini CLI result status "error", e.g. 429 /
        # "fetch failed") is an API failure, not the model declining to plan: the question becomes an error row and is
        # rerun, instead of being answered with the question-independent overview (as happened to YT MCQ q686).
        last = [e for e in events(out2) if e.get('type') == 'result']
        if last and last[-1].get('status') == 'error':
            raise PlannerAPIError(str((last[-1].get('error') or {}).get('message', ''))[:300])
    return plan or {}


class PlannerAPIError(Exception):
    pass


def _claim(out_dir, idx, preds_path):
    """NATIVE_CLAIM=1 (2026-12-05, the user: Argon 36 agents + Sol 12, Sol grows when Argon ends): several native.py
    processes share one job file. A question is taken by creating <run>/claims/qNNNN (O_EXCL, holds the PID); another
    live process's claim, or an existing answer, means skip. A dead process's claim is taken over. Scheduling only."""
    d = out_dir / 'claims'
    d.mkdir(exist_ok=True)
    c = d / f'q{idx:04d}'
    for _ in range(2):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                pid = int(c.read_text() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and pid != os.getpid():
                try:
                    os.kill(pid, 0)
                    return False                    # another live process has it
                except PermissionError:
                    return False                    # alive (another user's process)
                except ProcessLookupError:
                    pass
            c.unlink(missing_ok=True)
    else:
        return False
    for line in preds_path.read_text().splitlines() if preds_path.exists() else []:
        r = json.loads(line)
        if r['index'] == idx and ((not r.get('error') and r.get('prediction')) or
                                  (r.get('error') and OVERSIZE.search(str(r['error'])))):
            return False                            # answered (or final oversize, 2026-12-06) by another process meanwhile
    return True


def run_one(q, idx, args, out_dir, lock, preds_path, gpu_slots):
    if os.environ.get('NATIVE_CLAIM') == '1' and not _claim(out_dir, idx, preds_path):
        return None
    gpu = gpu_slots.get() if gpu_slots else None
    try:
        return _run_one(q, idx, args, out_dir, lock, preds_path, gpu)
    finally:
        if gpu_slots:
            gpu_slots.put(gpu)


def _run_one(q, idx, args, out_dir, lock, preds_path, gpu):
    item = args.items[idx]
    src = args.dataset / q['video_path']
    tag = f'q{idx:04d}'
    workspace, trace = out_dir / 'work' / tag, out_dir / 'traces' / tag
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    trace.mkdir(parents=True, exist_ok=True)
    (workspace / 'scratch').mkdir()
    vpath = workspace / VIDEO_PATH[args.agent]
    vpath.parent.mkdir(exist_ok=True)
    if args.bench in ('vstat', 'hss'):           # HSS: open answers, same leaderboard-style prompt
        system, user, schema, answer_key = vstat_prompts(args.agent, q, src)
    else:
        (system, user, schema), answer_key = lb_prompts(args.agent, item), 'answer_letter'
    again = answer_again(args.agent, answer_key)
    if args.v5 and args.no_overview:
        # Ablation: v5 without the prepared overview (vt + the check turn, whose digest is then only the agent's own
        # vt measurements; no unopened close-ups to list).
        os.link(src, vpath)
        user = (user + '\n\n' + (V5_NOTE_NO_OVERVIEW_TOOLS[args.observation] if args.tools == 'models' else V5_NOTE_NO_OVERVIEW) + '\n\n'
                + args.vt_paragraph)
    elif args.v5:
        # The overview is built under the dataset's file name (same cached passes and evidence as the DeepSeek v5
        # run), then the video takes the leaderboard's name and the overview text follows it.
        orig = workspace / src.name
        os.link(src, orig)
        if args.plan_agent:             # --plan-agent: the model's own plan, made by a session that may watch the video
            try:
                plan = agent_plan(q, src, args, out_dir, tag, trace, gpu)
            except PlannerAPIError as e:
                rec = dict(index=idx, item_id=item, video_path=q['video_path'], source_task=q.get('source_task'),
                           answer_type=q['answer_type'], question=q['question'], answer=q['answer'], prediction=None,
                           answer_line_found=False, correct=None, error=f'planner API error: {e}', timed_out=False,
                           wall_seconds=None, trace=str(trace), agent=args.agent, model=args.model, v5=args.v5,
                           no_overview=args.no_overview, gpu=gpu, first_answer=None, reconciled=None,
                           resumed_for_answer=False)
                with lock:
                    with open(preds_path, 'a') as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                shutil.rmtree(workspace, ignore_errors=True)
                return rec
        elif args.plans is not None:    # --plan-file: the model's own plan (made beforehand, same prompt); never DeepSeek's
            import hashlib
            plan = args.plans[hashlib.sha1((rv.PLAN_PROMPT + q['question']).encode()).hexdigest()]
        elif args.deepseek_plans:       # --deepseek-plans: only to reproduce the superseded runs (before 2026-12-05)
            plan = rv.question_plan(q['question'], 'deepseek')
        else:
            raise RuntimeError('no plan source')            # main() refuses to start without one
        server = args.vt_servers.get(gpu) if args.vt_servers else None
        ov = rv.prepare_overview(orig, workspace, trace, plan, server)
        if args.agent == 'gemini':
            split = gemini_screen_overview(workspace, VERTEX_DUMMY_KEY if GEMINI_ROUTE == 'vertex' else
                                           os.environ['OPENROUTER_API_KEY'] if GEMINI_ROUTE == 'openrouter'
                                           else os.environ['MODEL_PROXY_API_KEY'], trace)
            for name, ps in split.items():           # point the overview text at the parts
                base = Path(name).name
                ov = ov.replace(base, ' + '.join(ps))
            if split:
                ov += ('\n(Some overview images were split into parts, *_partN, because the model provider rejected '
                       'the full page; together the parts show the same frames.)')
        os.rename(orig, vpath)
        ov = ov.replace(src.name, VIDEO_PATH[args.agent])
        for f in (workspace / 'overview').rglob('*'):
            if f.suffix in ('.txt', '.json', '.md') and f.is_file():
                t = f.read_text(errors='replace')
                if src.name in t:
                    f.write_text(t.replace(src.name, VIDEO_PATH[args.agent]))
        user = (user + '\n\n' + (V5_NOTE_TOOLS[args.observation] if args.tools == 'models' else V5_NOTE) + '\n\n' + args.vt_paragraph
                + '\n\n' + ov)
    else:
        os.link(src, vpath)
    prompt = user                                   # (Gemini's prompt already starts with the leaderboard preamble)
    (trace / 'prompt.txt').write_text(prompt)
    if system:
        (trace / 'system_prompt.txt').write_text(system)
    env = cli_env(args, workspace, gpu)
    if args.vt_servers and gpu in args.vt_servers:
        env['VT_SERVER'] = args.vt_servers[gpu]
    args_local = argparse.Namespace(**vars(args))
    args_local.call_env = env
    args_local.answer_key = answer_key
    started, error, timed_out = time.monotonic(), None, False
    left = lambda: max(300, args.timeout - (time.monotonic() - started)) if args.timeout else None
    out, rc = call(args_local, workspace, trace, '', cli_cmd(args_local, workspace, system, schema), prompt, env,
                   args.timeout or None)
    outs = [out]
    letter, sid = answer_of(args_local, out, workspace)
    if rc is not None and rc < 0:
        timed_out = True
        if not letter:
            error = f'killed after {args.timeout}s without an answer'
    elif rc != 0 and not letter:
        error = f'exit {rc}: ' + (trace / 'stderr.txt').read_text(errors='replace')[-400:].strip()
    # v5 (as run_eval.py): a session that ended without an answer (e.g. Gemini's empty reply after viewing images)
    # is resumed once to ask for it.
    resumed_for_answer = False
    if (args.v5 or args.nudge) and not letter and not error and sid:
        if args.agent == 'gemini':
            (workspace / 'scratch' / 'answer.json').unlink(missing_ok=True)
        task = ('You stopped without giving a final answer. Using what you have already found, answer the question '
                'now. ' + again[len('Then '):][:1].upper() + again[len('Then ') + 1:])
        out3, rc3 = call(args_local, workspace, trace, '_resume',
                         cli_cmd(args_local, workspace, system, schema, resume=sid), task, env, left())
        outs.append(out3)
        letter, sid3 = answer_of(args_local, out3, workspace)
        sid = sid3 or sid
        resumed_for_answer = bool(letter)
    if args.agent == 'gemini' and not letter and not error:
        # 2026-12-06 (user ruling + audit): a Gemini session (incl. the resume turn) that ended on an API error used to be
        # written as a no-answer row with error None. Now: context overflow -> oversize error (final, counted wrong, not
        # rerun; matches OVERSIZE); any other API error (429, fetch failed, empty error) -> 'agent API error' (rerun).
        res = [e for o in outs for e in events(o) if e.get('type') == 'result']
        if res and res[-1].get('status') == 'error':
            msg = str((res[-1].get('error') or {}).get('message', ''))
            error = (('oversize: input token count exceeds the limit: ' + msg[:300]) if 'input token count exceeds' in msg else
                     ('agent API error: ' + (msg[:300] or 'Gemini CLI result status error, no message')))
    first_answer, reconciled = letter, None
    if args.v5 and not args.no_check and letter and sid and not timed_out:
        (trace / 'session.jsonl').write_text(to_session(args, outs, workspace))
        digest = rv.measurement_digest(trace / 'session.jsonl')
        unopened = rv.unopened_evidence(trace / 'session.jsonl', workspace)
        task = rv.RECONCILE.replace('{marker}\nANSWER: <your answer>', '{marker}').format(
            digest=digest or '(no vt measurements were run)', marker=again,
            unopened=rv.UNOPENED.format(files='\n'.join(unopened)) if unopened else '')
        (trace / 'reconcile_prompt.txt').write_text(task)
        if args.agent == 'gemini':
            (workspace / 'scratch' / 'answer.json').unlink(missing_ok=True)
        if args.agent == 'codex':
            (workspace / '_home' / 'state' / 'final.json').unlink(missing_ok=True)
        out2, rc2 = call(args_local, workspace, trace, '_reconcile',
                         cli_cmd(args_local, workspace, system, schema, resume=sid), task, env, left())
        outs.append(out2)
        l2, _ = answer_of(args_local, out2, workspace)
        if l2:
            letter, reconciled = l2, True
        else:
            reconciled = False
    (trace / 'session.jsonl').write_text(to_session(args, outs, workspace))
    if (workspace / 'vt_out').is_dir():
        shutil.copytree(workspace / 'vt_out', trace / 'vt_out', dirs_exist_ok=True)
    if args.agent == 'codex':
        for f in (workspace / '_home' / '.codex' / 'sessions').rglob('*.jsonl'):
            shutil.copy2(f, trace / ('rollout_' + f.name))
    if args.agent == 'gemini' and (workspace / '_home' / 'telemetry.jsonl').exists():
        shutil.copy2(workspace / '_home' / 'telemetry.jsonl', trace / 'telemetry.jsonl')
    if args.agent == 'gemini' and (workspace / 'scratch' / 'answer.json').exists():
        shutil.copy2(workspace / 'scratch' / 'answer.json', trace / 'answer.json')
    rec = dict(index=idx, item_id=item, video_path=q['video_path'], source_task=q.get('source_task'),
               answer_type=q['answer_type'], question=q['question'], answer=q['answer'], prediction=letter,
               answer_line_found=bool(letter), correct=None if error else rv.score(q, letter or ''),
               error=error, timed_out=timed_out, wall_seconds=round(time.monotonic() - started, 1), trace=str(trace),
               agent=args.agent, model=args.model, v5=args.v5, no_overview=args.no_overview, gpu=gpu, first_answer=first_answer,
               reconciled=reconciled, resumed_for_answer=resumed_for_answer)
    with lock:
        with open(preds_path, 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    shutil.rmtree(workspace, ignore_errors=True)
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--agent', choices=['claude', 'codex', 'gemini'], required=True)
    p.add_argument('--model', required=True, help='model id as the CLI names it, e.g. claude-opus-5-5, gpt-6.1-sol')
    p.add_argument('--name', help='run folder name (or use --jobs)')
    p.add_argument('--v5', action='store_true', help='add vt, the prepared overview and the check turn')
    p.add_argument('--openai-direct', action='store_true',
                   help='codex only (2026-12-05): the OpenAI API directly with OPENAI_API_KEY (the user own key, '
                        '~/.secrets/openai.env), not the Kaggle proxy; same Codex settings otherwise')
    p.add_argument('--first-party', action='store_true',
                   help='claude only: Anthropic directly with this machine\'s Claude Code login, not the Kaggle proxy')
    p.add_argument('--no-overview', action='store_true', help='with --v5: ablation without the prepared overview')
    p.add_argument('--no-check', action='store_true',
                   help='with --v5: skip the consistency check turn (2026-11-25, cost: over all 3,552 paper sessions it '
                        'changed 1.5%% of answers, net -3); compare with the text arm\'s first_answer')
    p.add_argument('--nudge', action='store_true',
                   help='bare runs too: a session that ends without an answer is resumed once to ask for it (as v5 '
                        'always does), and no-answer rows are redone on resume. For models not on the leaderboard '
                        '(Gemini 4 Hydrogen ends turns mid-task); the user, 2026-11-14')
    p.add_argument('--bench', choices=['videoindex', 'vstat', 'hss'], default='videoindex',
                   help='vstat: VSTAT questions in the leaderboard protocol (prompts built from the leaderboard\'s own '
                        'text; numeric answers as answer_number, scored by VSTAT MRA in score.py)')
    p.add_argument('--sample', help='with --bench vstat: frozen sample name (scripts/evaluation/frozen_samples/NAME.json)')
    p.add_argument('--index', type=int, action='append', default=[])
    p.add_argument('--all', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--timeout', type=int, default=3600,
                   help='seconds per question, 0 = no limit (the user, 2026-11-13: record overtime answers and count '
                        'them wrong at grading, so results past the leaderboard\'s 3600 s can still be compared)')
    p.add_argument('--runs', type=Path, default=rv.DEFAULT_RUNS)
    p.add_argument('--servers', help='JSON {gpu: url} written by vt_shared_servers.py (else this run starts its own)')
    p.add_argument('--slurm', action='store_true',
                   help='with --v5: run the vt servers as a SLURM GPU job (vt_slurm.py; slurm: in config.yaml), the '
                        'agents here')
    p.add_argument('--observation', choices=['json', 'overlay'], default='json',
                   help='with --v5: how vt results reach the agent: json (v5) or overlay (ablation: measurements drawn '
                        'on frames, sealed vt client; as run_eval.py --observation overlay)')
    p.add_argument('--tools', choices=['vt', 'models'], default='vt',
                   help='with --v5: vt = the intent-level commands; models = the tool-menu ablation (flat commands, one '
                        'per model: sam3, siglip, depth-anything, moge, vitpose, ocr, whisper, ...): raw outputs, or with '
                        '--observation overlay drawn on frames and charts by vtools/observe_flat.py (2026-12-06)')
    p.add_argument('--plan-file', type=Path,
                   help='with --v5: question plans written by the answering model itself (JSON sha1(PLAN_PROMPT + '
                        'question) -> plan, e.g. runs/_argon_plans.json) instead of the cached DeepSeek plans; a '
                        'missing plan is an error (2026-12-05)')
    p.add_argument('--deepseek-plans', action='store_true',
                   help='with --v5: DeepSeek\'s cached text-only plans (what every native v5 run before 2026-12-05 '
                        'silently used); only to reproduce those superseded runs')
    p.add_argument('--plan-agent', action='store_true',
                   help='with --v5: the plan ablation - the question plan is written by the model itself in a session '
                        'that may watch the video (no vt, no answer); see agent_plan (2026-12-05)')
    p.add_argument('--jobs', type=Path,
                   help='shared queue (2026-12-05): JSON list of {"name", "bench", "sample" | "all": true | "index": [..]};'
                        ' every run\'s questions go into ONE queue, longest video first, over one pool of --workers '
                        'agents and one set of vt servers; outputs stay per run (predictions, traces, run.json)')
    args = p.parse_args()
    args.plans = json.loads(args.plan_file.read_text()) if args.plan_file else None
    if args.observation == 'overlay':
        if not args.v5:
            sys.exit('--observation overlay needs --v5')
        if args.servers:
            sys.exit('--observation overlay starts its own vt servers (shared servers serve JSON)')
        os.environ['VT_OBSERVATION'] = 'overlay'          # before the GPU servers and agents start: both inherit it
    else:
        os.environ.pop('VT_OBSERVATION', None)
    if args.plan_file and args.plan_agent:
        sys.exit('--plan-file and --plan-agent are two different plan sources: give one')
    if (args.plan_file or args.plan_agent) and not args.v5:
        sys.exit('--plan-file / --plan-agent need --v5')
    if args.v5 and not (args.plan_file or args.plan_agent or args.deepseek_plans):
        # 2026-12-07: native runs used to take DeepSeek's cached plans silently (rv.question_plan(..., 'deepseek')),
        # so the Gemini/GPT v5 runs before 2026-12-05 had another model's plans. The plan source is now explicit.
        sys.exit('--v5 needs a plan source: --plan-file (the model\'s own plans, made with make_plans.py) or '
                 '--plan-agent; --deepseek-plans reproduces the superseded runs that used DeepSeek\'s plans')
    if args.v5 and args.tools == 'models':
        # Tool-menu ablation (ablation-actions 2fe188b; native CLIs 2026-12-06): one flat shell command per model, the
        # vt server runs them; the vt code and the model environment are hidden from the agent, so the models are
        # reachable only through the flat commands. Text mode: bin_tools/ (raw outputs, as DeepSeek's and Sol's runs);
        # overlay mode: bin_tools_sealed/ (results drawn by vtools/observe_flat.py, as Argon's run), plus the folder of
        # numeric sidecars (VT_FLAT_PRIVATE: masks, maps, embeddings; deleted after drawing), hidden too.
        rv.TOOLS = 'models'
        venv = (rv.HERE / '.venv').resolve()
        hide = [str(rv.HERE / 'vtools'), str(venv), str(venv.parent / 'vtools')]
        if args.observation == 'overlay':
            private = rv.HERE / '.flat_private'
            private.mkdir(exist_ok=True)                  # must exist when the sandbox is built (hidden as a folder)
            os.environ['VT_FLAT_PRIVATE'] = str(private)  # before the vt servers start: they inherit it
            hide.append(str(private))
        cur = [h for h in os.environ.get('VT_SANDBOX_HIDE', '').split(':') if h]
        os.environ['VT_SANDBOX_HIDE'] = ':'.join(cur + [h for h in hide if h not in cur])
    if args.openai_direct:
        if args.agent != 'codex':
            sys.exit('--openai-direct is for --agent codex only')
        if not os.environ.get('OPENAI_API_KEY'):
            sys.exit('OPENAI_API_KEY is not set: add its key file under keys: in config.yaml (or source it)')
    elif GEMINI_ROUTE == 'vertex' and args.agent == 'gemini':
        try:
            urllib.request.urlopen(GEMINI_BASE + '/v1beta/models/x', timeout=10)
        except urllib.error.HTTPError:
            pass                                       # relay is up (it answers, even with an error)
        except Exception:
            sys.exit(f'start the Vertex relay first (expected at {GEMINI_BASE}; see archive/runs/_vertex_relay.py)')
    elif (GEMINI_ROUTE == 'openrouter' and args.agent == 'gemini') or (CODEX_ROUTE == 'openrouter' and args.agent == 'codex'):
        if not os.environ.get('OPENROUTER_API_KEY'):
            sys.exit('OPENROUTER_API_KEY is not set: add its key file under keys: in config.yaml (or source it)')
    elif not os.environ.get('MODEL_PROXY_API_KEY'):
        sys.exit('MODEL_PROXY_API_KEY is not set: add its key file under keys: in config.yaml (or source it)')
    if args.jobs:
        specs = json.loads(args.jobs.read_text())
    else:
        if not args.name:
            sys.exit('--name (or --jobs) is required')
        specs = [dict(name=args.name, bench=args.bench, sample=args.sample, all=args.all, index=args.index)]
    runs = [_prepare(args, spec) for spec in specs]
    for r in runs:
        print(f'{r.args.name}: {len(r.todo)} to run; {args.agent} {args.model} v5={args.v5}'
              + (f' (shared queue, {len(runs)} runs, {args.workers} workers)' if args.jobs else
                 f', {args.workers} at a time'), flush=True)
    lock = threading.Lock()
    root = (args.runs.resolve() if args.jobs else runs[0].out_dir / 'work')
    logdir = (args.runs.resolve() / '_scheduler') if args.jobs else runs[0].out_dir
    logdir.mkdir(parents=True, exist_ok=True)
    slurm_servers = None
    if args.v5 and args.slurm:                      # vt servers as a SLURM GPU job (vt_slurm.py)
        import vt_slurm
        slurm_servers = vt_slurm.start(root, logdir, int(os.environ.get('VT_SLURM_GPUS', '1')), runs[0].args.name)
    gpus = list(slurm_servers) if slurm_servers else rv.visible_gpus()
    # VT_SERVERS_PER_GPU (2026-11-25): a vt server runs one job at a time, and one overview pass leaves its GPU partly
    # idle (decoding, drawing), so several servers per GPU raise throughput; slot "0.1" = second server on GPU 0.
    # Results do not change: every pass computes the same thing on any server.
    k = int(os.environ.get('VT_SERVERS_PER_GPU', '1'))
    if k > 1 and not slurm_servers:
        gpus = [f'{g}.{j}' for j in range(k) for g in gpus]
    gpu_slots = None
    if gpus:
        gpu_slots = queue.Queue()
        for n in range(args.workers):
            gpu_slots.put(gpus[n % len(gpus)])
    if slurm_servers:
        servers = slurm_servers
        vt_servers = {g: url for g, (url, _) in servers.items()}
    elif args.v5 and args.servers:                  # shared servers (vt_shared_servers.py), used by several runs
        servers = {}
        vt_servers = json.loads(Path(args.servers).read_text())
    else:
        servers = rv.start_vt_servers(gpus, root, logdir) if args.v5 and gpus else {}
        vt_servers = {g: url for g, (url, _) in servers.items()}
    if args.v5 and gpus and set(gpus) - set(vt_servers):
        sys.exit(f'no vt server for GPU slots {sorted(set(gpus) - set(vt_servers))}')
    for r in runs:
        r.args.vt_servers = vt_servers
    from concurrent.futures import ThreadPoolExecutor, as_completed
    # Longest video first (as run_eval's shared scheduler): one queue, free workers take the next longest question, so
    # long questions don't start last and leave a tail. Order only; answers are unaffected (2026-12-05).
    tasks = []
    for r in runs:
        for i in r.todo:
            try:
                d = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
                                          'csv=p=0', str(r.args.dataset / r.questions[i - 1]['video_path'])],
                                         capture_output=True, text=True, timeout=60).stdout.strip())
            except (ValueError, subprocess.SubprocessError):
                d = 0.0
            tasks.append((d, r, i))
    tasks.sort(key=lambda t: -t[0])
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_one, r.questions[i - 1], i, r.args, r.out_dir, lock, r.preds_path, gpu_slots):
                    (r, i) for _, r, i in tasks}
            for f in as_completed(futs):
                r, i = futs[f]
                tag = f'{r.args.name} q{i}' if args.jobs else f'q{i}'
                try:
                    res = f.result()
                    if res is None:                 # NATIVE_CLAIM: another process has this question
                        continue
                    mark = 'ERROR' if res['error'] else ('RIGHT' if res['correct'] else 'wrong')
                    print(f"[{tag}] {mark} {res['wall_seconds']}s: {res['prediction']!r} (gold {res['answer']!r})"
                          + (f" first {res['first_answer']!r}" if res['reconciled'] else '')
                          + (f" ERROR {res['error'][:200]}" if res['error'] else ''), flush=True)
                except Exception as e:
                    print(f'[{tag}] RUNNER ERROR {type(e).__name__}: {e}', flush=True)
    finally:
        for _, proc in servers.values():
            proc.terminate()
    for r in runs:
        rows = {}
        for line in r.preds_path.read_text().splitlines() if r.preds_path.exists() else []:
            row = json.loads(line)
            if row['index'] in r.picked:
                rows[row['index']] = row
        print(f'{r.args.name}: {sum(bool(x["correct"]) for x in rows.values())}/{len(rows)} correct; '
              f'{sum(1 for x in rows.values() if x["error"])} errors', flush=True)


def _prepare(base, spec):
    """One run of a (possibly shared) launch: its own args copy, questions, todo list and output folder; writes
    run.json and builds the vt indexes. Identical to the former single-run setup."""
    import copy
    import types
    args = copy.copy(base)
    args.name, args.bench = spec['name'], spec.get('bench', 'videoindex')
    args.sample, args.all, args.index = spec.get('sample'), bool(spec.get('all')), list(spec.get('index') or [])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.name):
        sys.exit('--name must be a safe folder name')
    args.dataset = {'vstat': VSTAT, 'hss': HSS}.get(args.bench, DATASET)
    args.route = 'deepseek'                         # only for run_eval's question plans (cached; unused with --plan-file)
    questions = rv.load_questions(args.dataset)
    if args.bench in ('vstat', 'hss'):
        args.items = {i: q.get('video_id', f'{args.bench}_{i}') for i, q in enumerate(questions, 1)}
        if args.sample:
            picked = sorted(json.load(open(SAMPLES / f'{args.sample}.json'))['indices'])
        else:
            picked = sorted(set(args.index))
        if args.index and args.sample:
            picked = [i for i in picked if i in set(args.index)]
    else:
        args.items = item_ids()
        picked = list(range(1, len(questions) + 1)) if args.all else sorted(set(args.index))
    if not picked:
        sys.exit(f'{args.name}: give --index N (repeatable), --all, or (vstat) --sample NAME')
    for i in picked:                                # the leaderboard prompt must exist and match our question
        if args.bench in ('vstat', 'hss'):
            continue
        _, user, _ = lb_prompts(args.agent, args.items[i])
        if questions[i - 1]['question'].split('\n')[0][:60] not in user:
            sys.exit(f'q{i}: leaderboard prompt does not match our question')
    if args.plans is not None and not args.plan_agent:  # every question must have the model's own plan before starting
        import hashlib
        miss = [i for i in picked if hashlib.sha1((rv.PLAN_PROMPT + questions[i - 1]['question']).encode()).hexdigest()
                not in args.plans]
        if miss:
            sys.exit(f'{args.name}: no own plan for {len(miss)} questions, e.g. q{miss[0]}')
    out_dir = (args.runs / args.name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / 'predictions.jsonl'
    done = set()
    if preds_path.exists():
        for line in preds_path.read_text().splitlines():
            r = json.loads(line)
            if not r.get('error') and (r.get('prediction') or not (args.v5 or args.nudge)):
                done.add(r['index'])            # v5: a question that ended without an answer is redone (resume step)
            elif (r.get('error') and OVERSIZE.search(str(r['error'])) and os.environ.get('NATIVE_RETRY_OVERSIZE') != '1'
                  and not key_rejected(out_dir, r['index'])):
                done.add(r['index'])            # oversized Gemini request: final, counted as no answer (see OVERSIZE)
            else:
                done.discard(r['index'])
    todo = [i for i in picked if i not in done]
    args.dsh_home = Path(os.environ.get('VT_DSH_HOME', rv.HOME / '.dsh_home'))
    args.bin_dirs = []
    agent_py = rv.HERE / 'agent-env' / 'bin' / 'python'
    shim = rv.HERE / '.agent_bin'
    shim.mkdir(exist_ok=True)
    for n in ('python3', 'python'):
        tmp = shim / f'.{n}.{os.getpid()}'           # renamed over: runs starting at once share it
        tmp.write_text(f'#!/bin/sh\nexec "{agent_py}" "$@"\n')
        tmp.chmod(0o755)
        os.replace(tmp, shim / n)
    args.bin_dirs.append(shim)
    args.vt_paragraph = ''
    if not args.v5:
        # Bare = the leaderboard protocol: the agent's python is only the evaluation environment (agent-env). Hide the
        # vt tools' environment (torch, OCR and vision models), which a bare agent could otherwise find and use.
        vt_env = str((rv.HERE / '.venv').resolve())
        if vt_env not in os.environ.get('VT_SANDBOX_HIDE', '').split(':'):
            os.environ['VT_SANDBOX_HIDE'] = ':'.join(p for p in [os.environ.get('VT_SANDBOX_HIDE', ''), vt_env] if p)
    if args.v5:
        if args.tools == 'models':                    # flat model commands (see main): raw outputs, or overlays
            overlay = args.observation == 'overlay'
            args.bin_dirs.insert(0, rv.HERE / ('bin_tools_sealed' if overlay else 'bin_tools'))
            args.vt_paragraph = (rv.HERE / ('prompt_tools_overlay.txt' if overlay else 'prompt_tools.txt')).read_text().strip()
        else:
            args.bin_dirs.insert(0, rv.HERE / ('bin_sealed' if args.observation == 'overlay' else 'bin'))
            args.vt_paragraph = (rv.HERE / 'prompt_vtools.txt').read_text().strip()
        rv.SPEECH_OVERVIEW = True
        for n, i in enumerate(sorted({questions[i - 1]['video_path']: i for i in todo}.values()), 1):
            v = args.dataset / questions[i - 1]['video_path']
            print(f'[{args.name} index {n}] vt index build {v.name}', flush=True)
            subprocess.run([str(rv.HERE / 'bin' / 'vt'), 'index', 'build', str(v)], stdout=subprocess.DEVNULL)
    json.dump(dict(dataset=str(args.dataset), bench=args.bench, sample=args.sample, picked=picked, agent=args.agent, model=args.model, v5=args.v5, no_overview=args.no_overview, no_check=args.no_check, codex_route=('openai-direct' if args.openai_direct else CODEX_ROUTE) if args.agent == 'codex' else None, plan_file=str(args.plan_file) if args.plan_file else None, plan_source=('own agent that may watch the video (--plan-agent)' if args.plan_agent else 'own (--plan-file)' if args.plan_file else 'deepseek cache (--deepseek-plans)' if args.deepseek_plans else None), plan_agent=args.plan_agent, nudge=args.nudge, observation=args.observation, tools=args.tools if args.v5 else None, sandbox_hide=os.environ.get('VT_SANDBOX_HIDE', ''), first_party=args.first_party,
                   scheduler=f'shared queue ({base.jobs.name}, {base.workers} workers)' if base.jobs else f'{base.workers} workers',
                   effort='max' if args.agent in ('claude', 'codex') else 'cli default', timeout=args.timeout,
                   cli={'claude': '2.1.300', 'codex': '0.154.0',
                        'gemini': {'064': '0.64.0', '057': '0.57.0'}[gemini_cli_ver(args.model)]
                        }[args.agent], proxy=(GEMINI_BASE + f' (NATIVE_GEMINI_ROUTE={GEMINI_ROUTE})') if (args.agent == 'gemini' and GEMINI_ROUTE in ('openrouter', 'vertex')) else PROXY,
                   code=rv.code_version()),
              open(out_dir / 'run.json', 'w'), indent=1)
    import types
    return types.SimpleNamespace(args=args, questions=questions, picked=picked, todo=todo, out_dir=out_dir,
                                 preds_path=preds_path)

if __name__ == '__main__':
    main()
