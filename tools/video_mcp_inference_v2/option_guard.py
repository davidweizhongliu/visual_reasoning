"""Reject adapters that hand the question's answer options to a model or ask it to choose one.

Adapters measure and describe (positions, tracks, keypoints, labels from the model's own label
set, scores). Deciding between the answer options is the answering agent's job, so adapter code
must neither contain an option's text nor ask a model for the preferred/correct option.
"""
import re

# Option text shorter than this (after whitespace collapsing) is not checked verbatim: short
# options ("A", "yes", "3", "tiger", a single class name) are ordinary words a measuring
# adapter may legitimately contain (label sets, comments). Sentence-like options are not.
MIN_OPTION_CHARS = 20

# "(A) text", "A. text", "A) text" at the start of a line of the question.
_OPTION_LINE = re.compile(r'^\s*(?:\(([A-Za-z0-9]{1,2})\)|([A-Za-z])[.)])\s+(\S.*?)\s*$')

_NOUNS = r'(?:options?|captions?|answers?|choices?|descriptions?|alternatives?|candidates?\s+(?:answers?|captions?))'
# Obvious constructs that ask a model to pick an answer rather than measure something.
CHOOSING_PATTERNS = [
    (re.compile(r'\b(?:which|what)\s+(?:one\s+)?(?:of\s+the\s+(?:following\s+)?)?' + _NOUNS + r'\b', re.I),
     'asks which option/caption/answer applies'),
    (re.compile(r'\b(?:best|correct|right|preferred|most\s+(?:likely|accurate|appropriate|suitable))\s+'
                + _NOUNS + r'\b', re.I),
     'asks for the best/correct/preferred option'),
    (re.compile(r'\b(?:choose|select|pick)\s+(?:the\s+|one\s+|an?\s+)?(?:best\s+|correct\s+|right\s+|most\s+\w+\s+)?'
                + _NOUNS + r'\b', re.I),
     'asks the model to choose/select an option'),
    (re.compile(r'\b(?:answer|respond|reply)\s+with\s+(?:only\s+)?(?:the\s+|a\s+|one\s+)?'
                r'(?:single\s+)?(?:letter|option|choice)\b', re.I),
     'asks for an answer letter'),
    (re.compile(r'\bmultiple[-\s]choice\b', re.I), 'frames the model input as a multiple-choice question'),
    (re.compile(r'\(\s*A\s*\)[^\n]{0,400}?\(\s*B\s*\)'), 'lists lettered answer options (A)...(B)'),
]


def _normal(text):
    return ' '.join(text.split()).casefold()


def answer_options(question):
    """Option texts listed in the question text, in order (empty for open questions)."""
    options = []
    for line in str(question or '').splitlines():
        match = _OPTION_LINE.match(line)
        if match:
            options.append(((match.group(1) or match.group(2)).upper(), match.group(3)))
    # A lone "A. ..." line in prose is not an option list.
    return options if len(options) >= 2 else []


def outsourcing_problems(adapter_code, question):
    """Reasons this adapter outsources the answer decision (empty list when it does not)."""
    code = _normal(adapter_code or '')
    problems = []
    for letter, text in answer_options(question):
        option = _normal(text)
        if len(option) >= MIN_OPTION_CHARS and option in code:
            problems.append(f'contains the text of answer option ({letter}) verbatim: {text[:80]!r}')
    raw = adapter_code or ''
    for pattern, reason in CHOOSING_PATTERNS:
        match = pattern.search(raw)
        if match:
            problems.append(f'{reason}: {match.group(0)[:80]!r}')
    return problems


def check_adapter(adapter_code, question):
    problems = outsourcing_problems(adapter_code, question)
    if problems:
        raise ValueError(
            'Adapter rejected: it outsources the answer decision (' + '; '.join(problems) + '). '
            'Adapters measure and describe what is in the frames (boxes, tracks, keypoints, depth, flow, '
            'text, audio events, labels from the model\'s own label set, scores); they never receive the '
            "question's answer options and never ask a model which option, caption or answer is correct or "
            'preferred. Remove the options and the selection prompt and output measurements instead; the '
            'answering agent compares the measurements with the options.')
