"""Keep existing reasoning checks and add external-output integrity checks only."""
import shared
from external_results import audit_external

base = shared.load('evidence_repair')
original_check = base.check_evidence


def check_evidence(workspace, source_sha256, raw, claim_review_context=None):
    result = original_check(workspace, source_sha256, raw, claim_review_context)
    try:
        result['external_models'] = audit_external(workspace, source_sha256)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result['hard_errors'].append('External-model provenance: ' + str(exc))
        result.update(status='needs_repair', evidence_rating='invalid', recovery_requested=True)
    return result


base.check_evidence = check_evidence
run_repair_loop = base.run_repair_loop
repair_prompt = base.repair_prompt
