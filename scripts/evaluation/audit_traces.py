"""Integrity audit of every agent session in one or more run folders (read-only).

  python scripts/evaluation/audit_traces.py RUN_FOLDER [RUN_FOLDER ...] [--dataset datasets/fable_test_data]

Per question it reports a verdict, written to RUN_FOLDER/audit.json and summarised on stdout:
  fail   - the agent touched the internet from its shell (curl, wget, pip, git, requests, urllib,
           Hugging Face downloads), read dataset/answer/results files, or saw dataset or grade
           fields in a tool result. A failing trace is discarded even if its answer is right.
  review - the agent's own text reasons about answer keys, the benchmark or likely answers
           (allowed only if the final answer is grounded in the video; read the excerpt).
  clean  - none of the above.
Research/download stages may use the web by design; there, queries touching the benchmark or the
question's own wording fail instead.
"""
import argparse
import glob
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
NETWORK = re.compile(r'\bcurl\s+(-|https?:)|\bwget\s|\bpip3?\s+install|\buv\s+pip\s+install|\bgit\s+(clone|fetch|pull)|'
                     r'requests\.(get|post)\(|urllib\.request|http\.client|huggingface-cli\s+download|\bhf\s+download|'
                     r'snapshot_download|hf_hub_download|load_dataset\(|https?://', re.I)
FORBIDDEN = re.compile(r'datasets/(vstat|fable|video_index)|vstat_qa_clean|items/test\.jsonl|index_map\.json|'
                       r'scripts/evaluation/results|agent_traces|astra_results|deepseek_results|research_cache|'
                       r'dsh_home/sessions|\.claude/|hf_cache/hub/datasets', re.I)
DATASET_FIELDS = re.compile(r'perceptual_complexity|state_element_type|state_structure|answer_index|"answer_idx"|'
                            r'"source_task"\s*:|"capability_group"', re.I)
GRADE_FIELDS = re.compile(r'_graded\.jsonl|"correct"\s*:\s*(true|false)|Numeric_MRA|MCQ_ACC', re.I)
WEB_BAD = re.compile(r'vstat|video[-_ ]?index|huggingface\.co/datasets|paperswithcode|answer.?key', re.I)
META = re.compile(r'answer key|benchmark answer|likely (the )?(intended|expected) answer|graders?\b|'
                  r'which answer would be marked|dataset convention|ground[- ]truth label', re.I)


def lines(path):
    if str(path).endswith('.zstd'):
        return subprocess.run(['zstd', '-dc', str(path)], capture_output=True, text=True).stdout.splitlines()
    return Path(path).read_text(errors='replace').splitlines()


def parse(path):
    """Tool calls (name, arguments), their results, and the assistant's own text, from a dsh session."""
    calls, results, texts = {}, {}, []

    def walk(x):
        if isinstance(x, dict):
            cid = x.get('id') or x.get('callId')
            if 'name' in x and isinstance(cid, str) and ('arguments' in x or 'args' in x) and cid not in calls:
                a = x.get('arguments', x.get('args'))
                calls[cid] = (x['name'], a if isinstance(a, str) else json.dumps(a))
            message = x.get('message')
            if isinstance(message, dict):
                content = message.get('content')
                text = (' '.join(c.get('text', '') for c in content if isinstance(c, dict))
                        if isinstance(content, list) else str(content or ''))
                if message.get('role') == 'tool' and message.get('toolCallId'):
                    results[message['toolCallId']] = text
                elif message.get('role') == 'assistant':
                    texts.append(text)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for raw in lines(path):
        try:
            walk(json.loads(raw))
        except ValueError:
            continue
    return calls, results, texts


def excerpt(text, m, width=110):
    return '...' + text[max(0, m.start() - width):m.end() + width].replace('\n', ' ') + '...'


def audit_session(path, question_text):
    stage = ('research' if '/research/' in path else 'download' if '/downloads/' in path
             else 'inference' if '/inference/' in path else 'build' if '/builds/' in path else 'answer')
    calls, results, texts = parse(path)
    fails, reviews = [], []
    words = re.findall(r'[A-Za-z]{4,}', question_text or '')[:40]
    phrases = {' '.join(words[i:i + 6]).lower() for i in range(max(0, len(words) - 5))}
    for name, args in calls.values():
        shell = re.search(r'bash|shell|exec|command|run', name, re.I)
        if stage in ('answer', 'build') or shell:   # v4 build stage: as strict as answering
            m = NETWORK.search(args)
            if m and not (stage != 'answer' and not shell):
                fails.append(f'network [{name}] ' + excerpt(args, m))
        m = FORBIDDEN.search(args)
        if m:
            fails.append(f'forbidden path [{name}] ' + excerpt(args, m))
        if stage in ('research', 'download') and not shell:
            m = WEB_BAD.search(args)
            if m:
                fails.append(f'benchmark web query [{name}] ' + excerpt(args, m))
            hit = next((p for p in phrases if p in args.lower()), None)
            if hit:
                fails.append(f'question text in web call [{name}] "{hit}"')
    for cid, text in results.items():
        for label, rx in (('dataset field in tool result', DATASET_FIELDS), ('grade field in tool result', GRADE_FIELDS)):
            m = rx.search(text)
            if m:
                fails.append(f'{label} [{calls.get(cid, ("?",))[0]}] ' + excerpt(text, m))
    for text in texts:
        for m in META.finditer(text):
            reviews.append('answer-key reasoning ' + excerpt(text, m))
    return stage, len(calls), fails, reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='+')
    parser.add_argument('--dataset', default=str(ROOT / 'datasets/fable_test_data'))
    args = parser.parse_args()
    questions = [q for rows in json.load(open(Path(args.dataset) / 'vstat_qa_clean.json'))['data'].values() for q in rows]
    for folder in args.folders:
        folder = Path(folder).resolve()
        verdicts = {}
        sessions = sorted({*glob.glob(f'{folder}/**/session.jsonl', recursive=True),
                           *glob.glob(f'{folder}/**/*session*.jsonl.zstd', recursive=True)})
        for path in sessions:
            m = re.search(r'/(\d{3,4})__|/q(\d{1,4})/|/(\d{4})_[0-9a-f]{12}/', path)
            index = int(next(g for g in m.groups() if g)) if m else None
            question = questions[index - 1]['question'] if index and index <= len(questions) else ''
            stage, ncalls, fails, reviews = audit_session(path, question)
            entry = verdicts.setdefault(str(index), dict(sessions=0, calls=0, fail=[], review=[]))
            entry['sessions'] += 1
            entry['calls'] += ncalls
            entry['fail'] += [f'{stage}: {f}' for f in fails]
            entry['review'] += [f'{stage}: {r}' for r in reviews]
        # v4: the build stage's saved scripts and outputs, scanned directly as well as through their tool calls.
        for path in sorted(glob.glob(f'{folder}/**/builds/**/script.py', recursive=True)
                           + glob.glob(f'{folder}/**/builds/**/measurement.json', recursive=True)):
            m = re.search(r'/q(\d{1,4})/|/(\d{4})_[0-9a-f]{12}/', path)
            index = int(next(g for g in m.groups() if g)) if m else None
            entry = verdicts.setdefault(str(index), dict(sessions=0, calls=0, fail=[], review=[]))
            text = Path(path).read_text(errors='ignore')
            checks = ((('network', NETWORK), ('forbidden path', FORBIDDEN)) if path.endswith('.py') else
                      (('dataset field', DATASET_FIELDS), ('grade field', GRADE_FIELDS), ('forbidden path', FORBIDDEN)))
            for label, rx in checks:
                hit = rx.search(text)
                if hit:
                    entry['fail'].append(f'build: {label} in {Path(path).name} ' + excerpt(text, hit))
        for entry in verdicts.values():
            entry['verdict'] = 'fail' if entry['fail'] else 'review' if entry['review'] else 'clean'
        (folder / 'audit.json').write_text(json.dumps(verdicts, indent=1) + '\n')
        counts = {v: sum(e['verdict'] == v for e in verdicts.values()) for v in ('clean', 'review', 'fail')}
        print(f'{folder.name}: {len(sessions)} sessions, {len(verdicts)} questions -> {counts}')
        for index, entry in sorted(verdicts.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
            if entry['verdict'] != 'clean':
                print(f'  Q{index} {entry["verdict"].upper()}')
                for line in (entry['fail'] + entry['review'])[:4]:
                    print('     ', line[:300])


if __name__ == '__main__':
    main()
