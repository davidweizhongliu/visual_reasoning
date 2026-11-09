"""Exact-match parsing for event permutations and published count buckets.

These are discrete labels, not quantities eligible for VSTAT's relative-error credit.
"""
import re


def normalize_order(value):
    text = str(value).strip().strip('"\'').upper().rstrip('.')
    if not re.fullmatch(r'[A-Z](?:\s*(?:,|>|->|→|-)?\s*[A-Z])*', text):
        return None
    labels = re.findall(r'[A-Z]', text)
    if len(labels) != len(set(labels)):
        return None
    return ','.join(labels)


def normalize_count_bucket(value):
    text = ' '.join(str(value).strip().strip('"\'').lower().rstrip('.').split())
    match = re.fullmatch(r'(\d+)(?:\s*(\+|or more))?', text)
    if not match:
        return None
    return str(int(match[1])) + (' or more' if match[2] else '')


def structured_correct(record):
    parser = {'ordering': normalize_order, 'count_bucket': normalize_count_bucket}[record['answer_type']]
    prediction, answer = parser(record['prediction']), parser(record['answer'])
    return prediction is not None and answer is not None and prediction == answer
