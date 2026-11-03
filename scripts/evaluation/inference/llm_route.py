"""Which endpoint serves the evaluation model: DeepSeek's own API (default) or OpenRouter.

VR_LLM_ROUTE=deepseek|openrouter chooses explicitly. Unset, the route is openrouter when only
OPENROUTER_API_KEY is exported, and deepseek otherwise, so exporting one key is enough. The model is the same
either way (DeepSeek V4.1 Flash); scripts/evaluation/openrouter.patch.yml configures the OpenRouter route.
"""
import os
from pathlib import Path

PATCH = Path(__file__).resolve().parents[1] / 'openrouter.patch.yml'
OPENROUTER_MESSAGES = 'https://openrouter.ai/api/v1/messages'
OPENROUTER_MODEL = 'deepseek/deepseek-v4.1-flash-1017'


def route(env=None):
    env = os.environ if env is None else env
    chosen = env.get('VR_LLM_ROUTE') or (
        'openrouter' if env.get('OPENROUTER_API_KEY') and not env.get('DEEPSEEK_API_KEY') else 'deepseek')
    if chosen not in ('deepseek', 'openrouter'):
        raise ValueError('VR_LLM_ROUTE must be deepseek or openrouter')
    return chosen


def key_name(env=None):
    return 'OPENROUTER_API_KEY' if route(env) == 'openrouter' else 'DEEPSEEK_API_KEY'


def has_key(env=None):
    env = os.environ if env is None else env
    return bool(env.get(key_name(env)))


def dsh_patch_args(env=None):
    """Extra dsh arguments; append after every other --patch so this one sets the model."""
    return ['--patch', str(PATCH)] if route(env) == 'openrouter' else []
