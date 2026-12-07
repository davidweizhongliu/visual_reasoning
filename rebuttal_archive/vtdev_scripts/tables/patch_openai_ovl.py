import sys
from pathlib import Path
p = Path('/mnt/video/vr_native_ovl/harness/native.py'); s = p.read_text()
EDITS = [
 ("""    p.add_argument('--first-party', action='store_true',""",
  """    p.add_argument('--openai-direct', action='store_true',
                   help='codex only (2026-12-05): OpenAI's API directly with OPENAI_API_KEY (the user's own key, '
                        '~/.secrets/openai.env), not the Kaggle proxy; same Codex settings otherwise')
    p.add_argument('--first-party', action='store_true',"""),
 ("""    if not os.environ.get('MODEL_PROXY_API_KEY'):
        sys.exit('source ~/.secrets/kaggle.env first')""",
  """    if args.openai_direct:
        if args.agent != 'codex':
            sys.exit('--openai-direct is for --agent codex only')
        if not os.environ.get('OPENAI_API_KEY'):
            sys.exit('source ~/.secrets/openai.env first')
    elif not os.environ.get('MODEL_PROXY_API_KEY'):
        sys.exit('source ~/.secrets/kaggle.env first')"""),
 ("""    key = env['MODEL_PROXY_API_KEY']""", """    key = env.get('MODEL_PROXY_API_KEY')"""),
 ("""        if CODEX_ROUTE == 'openrouter':      # the key reaches the Codex process only (its shell inherits nothing)
            env['OPENROUTER_API_KEY'] = os.environ['OPENROUTER_API_KEY']""",
  """        if CODEX_ROUTE == 'openrouter':      # the key reaches the Codex process only (its shell inherits nothing)
            env['OPENROUTER_API_KEY'] = os.environ['OPENROUTER_API_KEY']
        if args.openai_direct:               # the user's own OpenAI key, Codex process only (shell inherits nothing)
            env['OPENAI_DIRECT_KEY'] = os.environ['OPENAI_API_KEY']"""),
 ("""        if CODEX_ROUTE == 'openrouter':
            # same model""",
  """        if args.openai_direct:
            # 2026-12-05: OpenAI's API directly with the user's own key; same model id and catalog as the Kaggle route
            model_id, provider = args.model, ('model_providers.kaggle={name="OpenAI API",base_url='
                                 '"https://api.openai.com/v1",env_key="OPENAI_DIRECT_KEY",wire_api="responses",'
                                 'stream_idle_timeout_ms=3600000}')
            catalog = CLI_ROOT / 'codex_catalog.json'
        elif CODEX_ROUTE == 'openrouter':
            # same model"""),
 ("""codex_route=CODEX_ROUTE if args.agent == 'codex' else None,""",
  """codex_route=('openai-direct' if args.openai_direct else CODEX_ROUTE) if args.agent == 'codex' else None,"""),
]
for old, new in EDITS:
    n = s.count(old)
    if n != 1: sys.exit(f'expected 1 match, found {n}: {old[:70]!r}')
    s = s.replace(old, new)
p.write_text(s); print('patched', p)
