"""Compare saved initial, final-candidate and gated predictions locally (no model calls)."""
import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path


def matches(candidate, answer, answer_type):
    candidate, answer = str(candidate).strip(), str(answer).strip()
    if not candidate or candidate == 'INSUFFICIENT_EVIDENCE':
        return False
    if answer_type == 'numeric':
        try:
            lhs, rhs = Decimal(candidate), Decimal(answer)
            return lhs.is_finite() and rhs.is_finite() and lhs == rhs
        except InvalidOperation:
            return False
    return candidate.casefold() == answer.casefold()


def compare(rows):
    summary = dict(rows=0, comparable_rows=0, missing_initial_prediction=0,
                   initial_correct=0, reviewed_correct=0, gated_correct=0,
                   changed=0, improved=0, regressed=0)
    for row in rows:
        summary['rows'] += 1
        initial = row.get('initial_prediction')
        if initial is None:
            attempts = row.get('evidence_repair_attempts', [])
            initial = attempts[0].get('check', {}).get('answer') if attempts else None
        if initial is None:
            summary['missing_initial_prediction'] += 1
            continue
        reviewed = row.get('reviewed_prediction')
        if reviewed is None:
            attempts = row.get('evidence_repair_attempts', [])
            reviewed = attempts[-1].get('check', {}).get('answer') if attempts else row.get('prediction', '')
        answer, kind = row['answer'], row.get('answer_type')
        before, after = matches(initial, answer, kind), matches(reviewed or '', answer, kind)
        summary['comparable_rows'] += 1
        summary['initial_correct'] += before
        summary['reviewed_correct'] += after
        summary['gated_correct'] += matches(row.get('prediction', ''), answer, kind)
        summary['changed'] += initial != reviewed
        summary['improved'] += after and not before
        summary['regressed'] += before and not after
    summary['metric'] = 'Exact numeric equality or case-insensitive text equality; no semantic grading.'
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path, nargs='+')
    args = parser.parse_args()
    rows = [json.loads(line) for path in args.predictions for line in path.read_text().splitlines() if line.strip()]
    print(json.dumps(compare(rows), indent=2))
