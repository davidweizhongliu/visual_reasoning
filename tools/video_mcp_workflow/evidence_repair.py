"""Workflow gate: the final ANSWER must be the one workflow_answer computed from the recorded steps.

Replaces the evidence-ledger checks of the base repair loop (which stays the turn driver): a turn
that ends without a computed answer, or with a different ANSWER line, is resumed in the same
session with the missing steps, up to VR_EVIDENCE_MAX_REPAIRS times.
"""
import importlib.util
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
EXPANDED = HERE.parent / 'video_mcp_expanded'
for folder in (EXPANDED, HERE.parent / 'video_mcp_v2'):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
import shared  # noqa: E402  (expanded loader: the same module instance the expanded gate patches)
from workflow import Workflow  # noqa: E402

base = shared.load('evidence_repair')
ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.+?)\s*$", re.MULTILINE)


class _NoVideo:
    def _load(self, video_path):
        raise ValueError('not needed for the gate')


def check_evidence(workspace, source_sha256, raw, claim_review_context=None):
    flow = Workflow(workspace, _NoVideo())
    state = flow.load()
    matches = ANSWER_LINE.findall(raw or '')
    answer = matches[-1].strip() if matches else None
    errors = []
    try:
        missing = flow.missing(state)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        missing = [f'workflow state could not be checked: {exc}']
    computed = (state.get('answer') or {}).get('value')
    phase = flow.phase()
    if missing:
        errors.append('Required workflow steps are missing: ' + ' | '.join(missing))
    elif phase == 'label':
        if not state.get('labelled'):
            errors.append('All steps are recorded but workflow_answer operation "labels" was not called.')
        elif answer != 'LABELLED':
            errors.append('End the labelling pass with the final line ANSWER: LABELLED.')
    elif computed is None:
        errors.append('All steps are recorded but workflow_answer was not called.')
    elif answer != computed:
        errors.append(f'The final ANSWER line ({answer}) differs from workflow_answer ({computed}). If a verdict '
                      'is wrong, revise it with workflow_review (revision_reason) and call workflow_answer again.')
    if phase == 'label' and not errors:
        computed = 'LABELLED'
    check = dict(status='needs_repair' if errors else 'accepted', hard_errors=errors, issues=[],
                 support_errors=[], targets=[], answer=answer, recovery_requested=bool(errors),
                 evidence_rating='workflow_complete' if not errors else 'workflow_incomplete',
                 workflow=dict(family=state.get('family'), missing=missing, computed_answer=computed),
                 event_audit=dict(fingerprint=[len(missing), computed, len(state.get('verdicts', {}))]))
    return check


def repair_prompt(check, remaining_seconds):
    return ('Continue the same question; the required workflow is not finished.\n' +
            '\n'.join('- ' + e for e in check['hard_errors']) +
            '\nUse workflow_status to see each step. Complete the steps with the workflow tools (they record '
            'your own observations; nothing is decided for you), call workflow_answer, and end your reply with '
            'the final_line it returns. Shared seconds remaining: ' + str(max(0, int(remaining_seconds))))


base.check_evidence = check_evidence
base.repair_prompt = repair_prompt
run_repair_loop = base.run_repair_loop
