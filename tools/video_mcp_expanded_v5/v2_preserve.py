import shared
from external_results import preserve_external

base = shared.load('v2_preserve')


def preserve_v2(workspace, trace_dir):
    result = base.preserve_v2(workspace, trace_dir)
    result['external_models'] = preserve_external(workspace, trace_dir)
    from built_tools import preserve_built
    result['built_tools'] = preserve_built(workspace, trace_dir)
    return result
