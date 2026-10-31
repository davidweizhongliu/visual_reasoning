"""Offline fixtures that traverse the actual workflow checkpoints."""
import json
from unittest.mock import patch

from research import ProbeResearch
from research_workflow import ResearchWorkflow
from candidate_queue import CandidateQueue


def complete_workflow(payload, workspace):
    browser = ProbeResearch(workspace)
    payload.setdefault('search_briefs', [dict(requirement_id=r['id'], use_case=r['fact_or_event_needed'],
        queries=['temporal state model primary documentation', 'temporal model benchmark comparison'])
        for r in payload['requirements'] if r['adequacy'] != 'sufficient'])
    payload.setdefault('discovery_leads', [])
    data = browser._read()
    for candidate in payload['external_candidates']:
        repo = data['repositories'][candidate['repository_id']]
        cite = candidate['citations'][0]
        if not any(l['repository_id'] == candidate['repository_id'] for l in payload['discovery_leads']):
            payload['discovery_leads'].append(dict(name=repo['repo_id'], requirement_ids=candidate['requirement_ids'][:],
                source_document_id=cite['document_id'], source_url=repo['url'], source_quote=cite['quote'],
                upstream_queries=[], repository_id=candidate['repository_id'], status='assessed',
                finding='Read the pinned original source and assessed the model.'))
    path = workspace / 'probe_report_draft.json'
    path.write_text(json.dumps(payload))
    CandidateQueue(workspace).add([dict(name=l['name'], requirement_ids=l['requirement_ids'],
                                      reason=l['finding']) for l in payload['discovery_leads']])
    workflow = ResearchWorkflow(workspace)
    workflow.advance('discover')
    for brief in payload['search_briefs']:
        capability = next((r.get('capabilities') or [r.get('capability')])[0] for r in payload['requirements'] if r['id'] == brief['requirement_id'])
        with patch('research.search_backend', return_value=[dict(href='https://example.org/model',
                        title='Synthetic model', body='Model documentation and performance')]):
            for query in brief['queries']:
                browser.web_search(query, capability)
    workflow.advance('verify')
    workflow.advance('select')
