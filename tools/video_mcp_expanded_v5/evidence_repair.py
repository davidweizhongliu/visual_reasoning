"""Keep existing reasoning checks and add external-output integrity checks only."""
import shared
from external_results import audit_external

base = shared.load('evidence_repair')
original_check = base.check_evidence


def check_evidence(workspace, source_sha256, raw, claim_review_context=None):
    result = original_check(workspace, source_sha256, raw, claim_review_context)
    # v5: answering has no model_builder_* tools; pending reruns are waited for or withdrawn with external_model_* tools.
    result['hard_errors'] = [e.replace('Await model_builder_status for: ', 'A model rerun you started has not '
                                       'finished: wait with external_model_status, or withdraw it with '
                                       'external_model_withdraw (request_id, reason): ')
                             for e in result['hard_errors']]
    try:
        result['external_models'] = audit_external(workspace, source_sha256)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result['hard_errors'].append('External-model provenance: ' + str(exc))
        result.update(status='needs_repair', evidence_rating='invalid', recovery_requested=True)
    try:   # v4: built tools are hash-checked and each useful one was run and inspected, or dismissed
        from built_tools import audit_built
        result['built_tools'] = audit_built(workspace, source_sha256)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result['hard_errors'].append('Built tools: ' + str(exc))
        result.update(status='needs_repair', evidence_rating='invalid', recovery_requested=True)
    return result


base.check_evidence = check_evidence
run_repair_loop = base.run_repair_loop
repair_prompt = base.repair_prompt
