"""Ranked probe (v3) with stable dataset-index selection; existing probe code is unchanged."""
import os
import requirements_probe_ranked_v3 as ranked

original_select = ranked.base.select_questions


def select_questions(dataset, **kwargs):
    limit = kwargs.pop('limit', 0)
    rows = original_select(dataset, limit=0, **kwargs)
    indices = {int(i) for i in os.environ.get('EXPANDED_INDICES', '').split(',') if i}
    if indices: rows = [r for r in rows if r['index'] in indices]
    return rows[:limit] if limit else rows


if __name__ == '__main__':
    ranked.base.select_questions = select_questions
    ranked.base.main()
