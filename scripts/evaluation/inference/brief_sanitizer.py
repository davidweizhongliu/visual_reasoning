"""v8: remove from a research brief the two kinds of content that caused v5's losses, keep the rest.

v5's research brief helped where it said WHAT decides the answer, WHEN and WHERE to look, WHAT to list and which
readings to compare (q31's decision rule, q57's pointer, q89's every-interval listing). It hurt where research
stated what something IS from its own viewing ("lime maxi dress", "clown") or set a condition for an option to pass
or fail ("only if gross at native scale", "occlusion is not exit") - the answering agent inherited those mistakes.

sanitize(text) asks the evaluation model, with no tools and no video, to rewrite the brief keeping the first kind
and replacing the second with neutral pointers. The model never sees the answer or the options' correctness; it
only edits research's notes. Results are cached by text hash outside the agent-visible folders, with the original
beside the rewrite for audit.

Endpoint: the run's own route (llm_route): DeepSeek's Anthropic-compatible API (DEEPSEEK_API_KEY) or the Kaggle
proxy (MODEL_PROXY_URL, MODEL_PROXY_API_KEY). Model: VR_BRIEF_SANITIZER_MODEL, default the run's model."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

import llm_route

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / 'scripts/evaluation/results/brief_sanitize_cache'   # hidden from agents with the rest of results/

INSTRUCTIONS = """You edit notes that a research assistant wrote after watching a video, before another agent answers
a multiple-choice or open question about that video. The answering agent will watch the video itself and check
everything. Your job is to remove two kinds of content from the notes and keep everything else.

REMOVE (replace with a neutral pointer to where to look, or delete):
1. Any claim about what something in the video IS, LOOKS LIKE or DOES, as observed by the research assistant:
   identities and categories of objects or people ("a lime maxi dress", "a clown", "the patterned trousers"),
   colours, states, counts, directions and events it reports seeing, and its judgements of mood or meaning.
   Replace with where to look, e.g. "the garment handled at 203-207 s", "the figure in the final shots".
2. Any statement that an answer option is true, false, likely, unlikely or should be excluded, and any condition
   that makes a particular option pass or fail beyond what the question's own wording says (e.g. "count option A
   only if the deformation is gross at native scale", "occlusion does not count as leaving"). Also remove any
   guess at the answer.

KEEP, unchanged in meaning:
- what kind of observation or measurement decides the answer, and the decision rule stated in the question's own
  terms without favouring any option (e.g. "the main topic is what most of the exchange is about, so compare how
  much of the conversation concerns each option");
- times, frames, places and things to inspect, as locations;
- instructions to find ALL candidate occurrences or referents, and alternative readings of the question to check;
- measurement routes, tools, their failure modes and validation checks;
- lines about prepared models and built tools.

Do not add new content, advice or interpretations. Keep the same line structure and headings (lines starting
"Needed", "Plan", "Suggested step", "Open gap", "route", etc.), dropping a line only if nothing remains after the
removals. Output only the edited notes."""


# v9 (VR_RESEARCH_BRIEF=leads): the middle option. v8 deleted research's observations, and on vidx_brief5 q142 that
# removed a correct negative observation ("no weapon, hands or attack motion visible" for the figure at 160-163 s);
# the answer flipped to the knife-attack option it ruled out. v9 keeps every observation, positive or negative, but
# as an explicitly unverified lead with its time window, and still removes option verdicts and answer guesses.
LEADS_INSTRUCTIONS = """You edit notes that a research assistant wrote after watching a video, before another agent answers
a multiple-choice or open question about that video. The answering agent will watch the video itself. Your job is to
mark the assistant's observations as unverified leads, remove its verdicts on answer options, and keep everything else.

MARK AS LEADS (keep the content; do not delete it, weaken it to a bare pointer, or strengthen it):
1. Every claim about what something in the video IS, LOOKS LIKE or DOES, as observed by the research assistant:
   identities and categories of objects or people, colours, states, counts, directions, text read, events seen,
   and also what it did NOT see ("no weapon visible in the inspected crops", "no subtitle at 113-122 s").
   Rewrite each as a lead that keeps its time window, how it was seen when stated (sampled frames, crops,
   subtitles, a tool) and its scope, e.g. "Lead (research, unverified): at 203-207 s the handled garment looked
   like a lime maxi dress (sampled frames)." or "Lead (research, unverified): in the crops of 160-163 s research saw
   no weapon, hands or attack motion." Keep research's stated uncertainty.

REMOVE (delete, or replace with a neutral pointer to where to look):
2. Any statement that an answer option is true, false, likely, unlikely or should be excluded, and any condition
   that makes a particular option pass or fail beyond what the question's own wording says (e.g. "count option A
   only if the deformation is gross at native scale", "occlusion does not count as leaving"), and any guess at the
   answer. An observation that bears on an option stays as a lead, stated without the verdict (keep "no weapon
   was visible", drop "so option C is unlikely").

KEEP, unchanged in meaning:
- what kind of observation or measurement decides the answer, and the decision rule stated in the question's own
  terms without favouring any option;
- times, frames, places and things to inspect;
- instructions to find ALL candidate occurrences or referents, and alternative readings of the question to check;
- measurement routes, tools, their failure modes and validation checks;
- lines about prepared models and built tools.

Do not add new content, advice or interpretations. Keep the same line structure and headings (lines starting
"Needed", "Plan", "Suggested step", "Open gap", "route", etc.), dropping a line only if nothing remains after the
removals. Output only the edited notes."""


def _call(text, model, instructions=INSTRUCTIONS):
    route = llm_route.route()
    prompt = instructions + '\n\nNOTES:\n' + text
    if route == 'kaggle':
        url = os.environ['MODEL_PROXY_URL'].rstrip('/') + '/openapi/chat/completions'
        body = dict(model=model, messages=[{'role': 'user', 'content': prompt}], max_tokens=16000)
        headers = {'Authorization': 'Bearer ' + os.environ['MODEL_PROXY_API_KEY'], 'Content-Type': 'application/json'}
        parse = lambda d: d['choices'][0]['message']['content']
    elif route == 'deepseek':
        key = os.environ['DEEPSEEK_API_KEY']
        url = 'https://api.deepseek.com/anthropic/v1/messages'
        body = dict(model=model, max_tokens=16000, messages=[{'role': 'user', 'content': prompt}])
        headers = {'Content-Type': 'application/json', 'x-api-key': key, 'anthropic-version': '2023-06-01'}
        parse = lambda d: ''.join(b.get('text', '') for b in d['content'] if b.get('type') == 'text')
    else:
        raise ValueError(f'brief sanitizer supports the deepseek and kaggle routes, not {route}')
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(request, timeout=900) as response:
                out = parse(json.load(response)).strip()
            if not out:
                raise ValueError('empty rewrite')
            return out
        # OSError covers URLError, TimeoutError and dropped connections (ConnectionResetError: vidx_brief5_v9 q76).
        except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
            if attempt == 3 or (isinstance(e, urllib.error.HTTPError) and e.code in (400, 401, 403)):
                raise
            time.sleep(15 * (attempt + 1))


def sanitize(text, tag='default', mode='sanitized'):
    """The brief with research's own descriptions and option pass/fail rules removed (mode 'sanitized', v8), or with
    its observations kept as unverified leads and option verdicts removed (mode 'leads', v9). Cached."""
    if not text.strip():
        return text
    instructions = {'sanitized': INSTRUCTIONS, 'leads': LEADS_INSTRUCTIONS}[mode]
    route = llm_route.route()
    model = os.environ.get('VR_BRIEF_SANITIZER_MODEL') or (
        os.environ.get('VR_LLM_MODEL', 'openai/gpt-5.6-sol') if route == 'kaggle' else 'deepseek-flash')
    key = hashlib.sha256(json.dumps([instructions, model, text]).encode()).hexdigest()
    folder = CACHE / tag
    folder.mkdir(parents=True, exist_ok=True)
    cached = folder / f'{key}.json'
    if cached.exists():
        return json.loads(cached.read_text())['sanitized']
    out = _call(text, model, instructions)
    cached.write_text(json.dumps(dict(model=model, route=route, mode=mode, original=text, sanitized=out),
                                 indent=1) + '\n')
    return out
