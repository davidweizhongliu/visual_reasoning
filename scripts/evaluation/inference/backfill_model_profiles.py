"""Add a cited, video-independent model profile to cached research entries.

One profile per model revision: research publishes a new entry each time it
assesses a model, so the documents of all its entries are pooled and the same
profile is attached to each of them. Input is only that saved model documentation: no question, video, rating
or grading data. Every profile item must quote that documentation verbatim, and
items that describe a specific video or question are dropped. An updated entry is
republished with its original evidence date and the superseded entry is removed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/video_mcp_probe'))
sys.path.insert(0, str(ROOT / 'tools/video_mcp_v2'))
from model_library import Library, read_json, write_json  # noqa: E402
from model_quality import PROFILE_ASPECTS, VIDEO_SPECIFIC, ProfileItem, normalize_whitespace  # noqa: E402

MAX_DOCUMENT_CHARS = 60_000
PROMPT = '''You are cataloguing a computer-vision model from its own documentation.
Repository: {repo}

Write a profile that helps decide, for ANY future video question, whether this model
is worth trying. Aspects: use_case (what it does: the task, the objects or actions,
the input it takes and what it outputs, e.g. "tracks the shuttlecock in badminton
broadcast video and outputs per-frame positions"; not architecture or usage tips),
training_domain (training data, sport/setting, viewpoint, resolution), strength and
weakness (documented accuracy, robustness, failure modes, things it cannot do) and
compute (hardware, speed, model size, architecture, how to run it). 3 to 10 items, at least one use_case. Each statement is one
short sentence (max 300 characters) stating what the documentation says; do not
speculate and do not mention any particular video or question.

Each item cites ONE verbatim excerpt (8 to 600 characters) copied exactly from one
document below, with that document's id. Copy words, numbers and punctuation
exactly; whitespace may differ.

Reply with JSON only: {{"profile": [{{"aspect": "...", "statement": "...",
"citation": {{"document_id": "...", "quote": "..."}}}}]}}

{documents}'''


def call_deepseek(prompt, model):
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        raise SystemExit('Export DEEPSEEK_API_KEY in your shell before running the backfill')
    # Same settings as the logic reviewer: thinking tokens count against max_tokens.
    body = dict(model=model, max_tokens=16384, thinking={'type': 'enabled'}, output_config={'effort': 'low'},
                messages=[dict(role='user', content=prompt)], stream=False)
    request = urllib.request.Request('https://api.deepseek.com/anthropic/v1/messages',
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json',
        'x-api-key': key, 'Authorization': 'Bearer ' + key, 'anthropic-version': '2023-06-01'})

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            raise ValueError('API redirect refused')
    with urllib.request.build_opener(NoRedirect).open(request, timeout=180) as response:
        reply = json.loads(response.read().decode())
    text = ''.join(b.get('text', '') for b in reply.get('content', []) if b.get('type') == 'text').strip()
    if reply.get('stop_reason') != 'end_turn' or not text:
        raise ValueError(f"Reply ended with stop_reason={reply.get('stop_reason')!r} and {len(text)} text characters")
    return text


def documents_text(payload):
    parts, budget = [], MAX_DOCUMENT_CHARS
    for doc in payload['documents'].values():
        content = doc.get('content', '')[:max(0, budget)]
        budget -= len(content)
        if content:
            parts.append(f"=== document_id: {doc['document_id']} ({doc.get('path') or doc.get('url')})\n{content}")
    return '\n\n'.join(parts)


def parse_reply(text):
    match = re.search(r'\{.*\}', text, re.S)
    if not match:
        raise ValueError('Reply contained no JSON object')
    return json.loads(match.group(0))['profile']


def valid_items(raw, payload):
    """Keep only schema-valid, verbatim-cited, video-independent items; report the rest."""
    documents = {k: normalize_whitespace(d.get('content', '')) for k, d in payload['documents'].items()}
    kept, rejected = [], []
    for item in raw if isinstance(raw, list) else []:
        try:
            citation = dict(item['citation'], supports=f"Documented {item['aspect']}")
            value = ProfileItem.model_validate(dict(item, citation=citation)).model_dump()
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(f'schema: {str(exc)[:120]}')
            continue
        if normalize_whitespace(value['citation']['quote']) not in documents.get(value['citation']['document_id'], ''):
            rejected.append('quote not found: ' + value['citation']['quote'][:80])
        elif VIDEO_SPECIFIC.search(value['statement']):
            rejected.append('video-specific: ' + value['statement'][:80])
        else:
            kept.append(value)
    return kept, rejected


def profile_for(payload, model, attempts=2):
    prompt = PROMPT.format(repo=payload['repository']['repo_id'], documents=documents_text(payload))
    problems = []
    for _ in range(attempts):
        try:
            kept, rejected = valid_items(parse_reply(call_deepseek(prompt, model)), payload)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            problems.append(str(exc)[:200])
            continue
        problems.extend(rejected)
        if any(i['aspect'] == 'use_case' for i in kept):
            return kept, problems
    return None, problems


def pooled(values):
    """All saved documents of one model revision; documents are content-addressed and verified."""
    documents = {}
    for value in values:
        for key, doc in value['payload']['documents'].items():
            if documents.setdefault(key, doc)['sha256'] != doc['sha256']:
                raise ValueError(f'Document {key} differs between entries')
    return dict(repository=values[0]['payload']['repository'], documents=documents)


def replace_entry(library, value, profile, documents):
    """Republish with the profile (adding any cited document of the same revision the entry
    lacks), keeping the original evidence date, then drop the old entry."""
    payload = {k: v for k, v in value['payload'].items() if k != 'policy_versions'}
    cited = {i['citation']['document_id'] for i in profile}
    payload['documents'] = dict(payload['documents'], **{k: documents[k] for k in sorted(cited)
                                                         if k not in payload['documents']})
    payload['facts'] = dict(payload['facts'], profile=profile)
    payload['evidence_at'] = value['payload'].get('evidence_at') or value['published_at']
    new_key = library.publish(payload, dict(stage='profile_backfill', source_entry_id=value['entry_id'],
                                            original_publication=value['publication']))
    with library.locked():
        index = read_json(library.root / 'index.json')
        index['entries'].pop(value['entry_id'], None)
        write_json(library.root / 'index.json', index)
        (library.root / 'entries' / f"{value['entry_id']}.json").unlink(missing_ok=True)
    return new_key


def pending(library):
    """Model revisions with any unprofiled research entry; ALL their entries are returned so
    that every entry of a model ends up with the same profile."""
    groups = {}
    for path in sorted((library.root / 'entries').glob('*.json')):
        try:
            value = library.read(path.stem)
        except (ValueError, OSError, KeyError):
            continue
        payload = value['payload']
        if payload['kind'] == 'research' and payload.get('documents'):
            repo = payload['repository']
            groups.setdefault((repo['kind'], repo['repo_id'].lower(), repo['revision']), []).append(value)
    return [values for values in groups.values()
            if any(not v['payload'].get('facts', {}).get('profile') for v in values)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'scripts/evaluation/results/research_cache/training')
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    library = Library(args.cache, max_age_days=365)
    todo = pending(library)[:args.limit]
    print(f'{len(todo)} models ({sum(map(len, todo))} research entries) without a profile in {args.cache}',
          flush=True)
    if args.dry_run:
        for values in todo[:20]:
            print(' ', values[0]['payload']['repository']['repo_id'], f'{len(values)} entries')
        return
    log = dict(started_at=datetime.now(timezone.utc).isoformat(), model=args.model, cache=str(args.cache), entries=[])

    def work(values):
        try:
            source = pooled(values)
            profile, problems = profile_for(source, args.model)
        except Exception as exc:  # One failed model must not stop the batch.
            source, profile, problems = None, None, [f'{type(exc).__name__}: {str(exc)[:200]}']
        return values, source, profile, problems

    with ThreadPoolExecutor(args.workers) as pool:
        for n, (values, source, profile, problems) in enumerate(pool.map(work, todo), 1):
            repo = values[0]['payload']['repository']['repo_id']
            row = dict(repo=repo, old_entries=[v['entry_id'] for v in values], rejected_items=problems)
            if profile:
                row.update(status='updated', profile=profile, new_entries=[
                    replace_entry(library, v, profile, source['documents']) for v in values])
            else:
                row.update(status='failed')
            log['entries'].append(row)
            print(f"[{n}/{len(todo)}] {row['status']}: {repo} ({len(profile or [])} items for "
                  f"{len(values)} entries, {len(problems)} rejected)", flush=True)
    log['finished_at'] = datetime.now(timezone.utc).isoformat()
    out = args.cache / f"profile_backfill_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
    write_json(out, log)
    done = sum(r['status'] == 'updated' for r in log['entries'])
    print(f'{done} models updated, {len(todo) - done} failed; log: {out}')


if __name__ == '__main__':
    main()
