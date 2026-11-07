"""Which endpoint serves the evaluation model: DeepSeek's own API (default), OpenRouter, or OpenAI's own API.

VR_LLM_ROUTE=deepseek|openrouter|openai|kaggle chooses explicitly. kaggle serves VR_LLM_MODEL (default
openai/gpt-6.1-sol) through Kaggle's model proxy with MODEL_PROXY_API_KEY and MODEL_PROXY_URL (kaggle.patch.yml). openai serves VR_LLM_MODEL (default gpt-5.6-sol) through
OpenAI's API with OPENAI_API_KEY (scripts/evaluation/openai.patch.yml); it is only used when chosen explicitly. Unset, the route is openrouter when only
OPENROUTER_API_KEY is exported, and deepseek otherwise, so exporting one key is enough. The model is the same
either way (DeepSeek V4.1 Flash); scripts/evaluation/openrouter.patch.yml configures the OpenRouter route.
"""
import os
from pathlib import Path

PATCH = Path(__file__).resolve().parents[1] / 'openrouter.patch.yml'
OPENAI_PATCH = Path(__file__).resolve().parents[1] / 'openai.patch.yml'
KAGGLE_PATCH = Path(__file__).resolve().parents[1] / 'kaggle.patch.yml'
OPENROUTER_MESSAGES = 'https://openrouter.ai/api/v1/messages'
OPENROUTER_MODEL = 'deepseek/deepseek-v4.1-flash-1017'


def route(env=None):
    env = os.environ if env is None else env
    chosen = env.get('VR_LLM_ROUTE') or (
        'openrouter' if env.get('OPENROUTER_API_KEY') and not env.get('DEEPSEEK_API_KEY') else 'deepseek')
    if chosen not in ('deepseek', 'openrouter', 'openai', 'kaggle'):
        raise ValueError('VR_LLM_ROUTE must be deepseek, openrouter, openai or kaggle')
    return chosen


def key_name(env=None):
    return {'openrouter': 'OPENROUTER_API_KEY', 'openai': 'OPENAI_API_KEY', 'kaggle': 'MODEL_PROXY_API_KEY'}.get(route(env), 'DEEPSEEK_API_KEY')


def has_key(env=None):
    env = os.environ if env is None else env
    return bool(env.get(key_name(env)))


def dsh_patch_args(env=None):
    """Extra dsh arguments; append after every other --patch so this one sets the model."""
    return {'openrouter': ['--patch', str(PATCH)], 'openai': ['--patch', str(OPENAI_PATCH)],
            'kaggle': ['--patch', str(KAGGLE_PATCH)]}.get(route(env), [])
