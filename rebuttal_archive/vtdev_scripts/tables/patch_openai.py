import sys
from pathlib import Path
EDITS = [
 # 1. flag
 ("""    p.add_argument('--first-party', action='store_true',""",
  """    p.add_argument('--openai-direct', action='store_true',
                   help='codex only (2026-12-05): OpenAI's API directly with OPENAI_API_KEY (the user's own key, '
                        '~/.secrets/openai.env), not the Kaggle proxy; same Codex settings otherwise')
    p.add_argument('--first-party', action='store_true',"""),
 # 2. startup check
 ("""    if not os.environ.get('MODEL_PROXY_API_KEY'):
        sys.exit('source ~/.secrets/kaggle.env first')""",
  """    if args.openai_direct:
        if args.agent != 'codex':
            sys.exit('--openai-direct is for --agent codex only')
        if not os.environ.get('OPENAI_API_KEY'):
            sys.exit('source ~/.secrets/openai.env first')
    elif not os.environ.get('MODEL_PROXY_API_KEY'):
        sys.exit('source ~/.secrets/kaggle.env first')"""),
 # 3. cli_env: key lookup tolerant, direct key for codex (only the CLI process gets it; the agent's shell inherits none)
 ("""    key = env['MODEL_PROXY_API_KEY']""", """    key = env.get('MODEL_PROXY_API_KEY')
    direct_key = os.environ.get('OPENAI_API_KEY') if args.openai_direct else None"""),
 ("""        env.update(CODEX_HOME=str(home / '.codex'), KAGGLE_PROXY_KEY=key)""",
  """        if args.openai_direct:
            env.update(CODEX_HOME=str(home / '.codex'), OPENAI_DIRECT_KEY=direct_key)
        else:
            env.update(CODEX_HOME=str(home / '.codex'), KAGGLE_PROXY_KEY=key)"""),
 # 4. provider
 ("""                  '-c', ('model_providers.kaggle={name="Kaggle model proxy",base_url="' + PROXY + '/openapi",'
                         'env_key="KAGGLE_PROXY_KEY",wire_api="responses",stream_idle_timeout_ms=3600000}'),
                  '-c', 'model_provider="kaggle"',""",
  """                  '-c', (('model_providers.openai_direct={name="OpenAI API",base_url="https://api.openai.com/v1",'
                          'env_key="OPENAI_DIRECT_KEY",wire_api="responses",stream_idle_timeout_ms=3600000}')
                         if args.openai_direct else
                         ('model_providers.kaggle={name="Kaggle model proxy",base_url="' + PROXY + '/openapi",'
                          'env_key="KAGGLE_PROXY_KEY",wire_api="responses",stream_idle_timeout_ms=3600000}')),
                  '-c', 'model_provider="openai_direct"' if args.openai_direct else 'model_provider="kaggle"',"""),
 # 5. run.json
 ("""                        }[args.agent], proxy=PROXY, code=rv.code_version()),""",
  """                        }[args.agent], proxy='https://api.openai.com/v1 (--openai-direct)' if args.openai_direct else PROXY,
                   code=rv.code_version()),"""),
]
for path in sys.argv[1:]:
    p = Path(path); s = p.read_text()
    for old, new in EDITS:
        n = s.count(old)
        if n != 1:
            sys.exit(f'{path}: expected 1 match, found {n}: {old[:70]!r}')
        s = s.replace(old, new)
    p.write_text(s); print('patched', path)
