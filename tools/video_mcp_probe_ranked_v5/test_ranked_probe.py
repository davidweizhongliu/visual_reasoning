"""Offline ranking, provenance, MCP and resume checks; no paid model calls."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

RANKED = Path(__file__).resolve().parent
from ranked_report import ProbeReport, validate_report, validate_plans
from test_v2 import Fixture
from research import ProbeResearch
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import ValidationError
from test_workflow_helpers import complete_workflow
from research_workflow import ResearchWorkflow, validate_leads
from candidate_queue import CandidateQueue
from report_draft import ReportDraft
from ranked_report import save_report

sys.path.insert(0, str(RANKED.parents[1] / 'scripts/evaluation/inference'))
import requirements_probe_ranked_v5 as runner


class RankedProbeTests(Fixture):
    def setUp(self):
        super().setUp()
        shutil.copy2(self.root / 'clip.mp4', self.root / 'input.mp4')
        refs = []
        for metadata, jpeg in self.inspector.inspect_frames('input.mp4', frame_indices=[0, 8, 19]):
            refs.append(self.evidence.register('input.mp4', 'video_frames', metadata, jpeg)['inspection_id'])
        (self.root / 'probe_inspections.json').write_text(json.dumps({'overview': True, 'detail': True}))
        self.payload = dict(
            video_assessment=dict(domain='synthetic_render: colour pattern', domain_evidence='Synthetic color pattern',
                image_quality='Sharp', camera_and_cuts='Static', target_visibility='Visible',
                temporal_resolution='10 fps', inspection_ids=refs, limits_of_inspection='Sampled frames'),
            question_semantics='Determine necessary motion evidence without counting events.', ambiguities=[],
            deciding_observations=[dict(observation='Order of the temporal state changes of the pattern',
                time_scale='adjacent frames', measured_best_by='specialised_model',
                reason='Per-frame state labels are denser than sampled viewing',
                routes=[dict(route_id='A', observe='Pattern state in every adjacent frame pair', method='specialised_model',
                             effort='medium', tools=[], failure_modes=['Motion blur between states'],
                             reason='Dense per-frame labels'),
                        dict(route_id='B', observe='Pattern state at a few sampled frames', method='by_eye', effort='low',
                             tools=['source_inspection'], failure_modes=['Short states between samples are missed'],
                             reason='Cheap first look')])],
            requirements=[dict(id='R1', fact_or_event_needed='Temporal state changes',
                operational_definition='Compare adjacent frames', required_precision='Per frame',
                depends_on=[], current_tools=['source_inspection'], adequacy='uncertain',
                adequacy_reason='Need temporal validation', inspection_ids=refs,
                failure_modes=['Missed transition'], validation_test='Inspect consecutive frames', capabilities=['object_state'], combination='')],
            external_candidates=[], research_summary='Synthetic candidate comparison.', remaining_gaps=[],
            proposed_workflow=['Validate temporal observations.'], feasibility='conditional_on_external_tools')
        self.payload['requirements'][0]['adequacy'] = 'uncertain'
        browser = ProbeResearch(self.root)
        with patch.object(browser, '_request_json', return_value={'items': []}):
            browser.search('object_state', source='github')
        candidates = []
        for name in ('first', 'fallback'):
            data = browser._read()
            repo = browser._register(data, kind='github', repo_id='org/' + name,
                revision='a' * 40, capability='object_state', url='https://github.com/org/' + name)
            document_id = 'D' + name
            data['documents'][document_id] = {'repository_id': repo['repository_id'],
                'content': 'Temporal state model with downloadable checkpoint. Released 2025. SyntheticModel F1 95.0 percent on SyntheticStates test, adjacent frames at 10 fps. Supports static sharp color patterns. Download weights.pt and run predict.py. Released under the MIT License.'}
            browser._save(data)
            candidates.append(dict(repository_id=repo['repository_id'], requirement_ids=['R1'],
                decision='conditional', rationale='Needs testing on this clip', training_domain_fit='Unknown',
                resolution_and_blur_fit='Unknown', camera_and_occlusion_fit='Unknown', temporal_fit='Unknown',
                inputs_and_outputs='Frames to states', weights_availability='Checkpoint documented',
                license_and_compute='Unknown', integration_or_retraining='Adapter needed',
                validation_before_use='Compare transitions against visible frames', unknowns=['Domain fit'],
                citations=[dict(document_id=document_id, quote='Temporal state model with downloadable checkpoint.',
                    supports='Documented input capability')]))
        for i, candidate in enumerate(candidates):
            def cite(quote):
                return dict(document_id=candidate['citations'][0]['document_id'], quote=quote, supports='Synthetic test evidence')
            candidate['quality'] = dict(
                release=dict(year=2025, kind='checkpoint_release', citation=cite('Released 2025.')),
                benchmarks=[dict(metric='F1', value=95.0, unit='percent', dataset='SyntheticStates', split='test',
                    protocol='adjacent frames at 10 fps', evaluated_model='SyntheticModel', applies_to_candidate=True,
                    requirement_ids=['R1'], assessment='meets_need', relevance_and_limitations='Fixture temporal accuracy; on-video test still required.',
                    citations=[cite('SyntheticModel F1 95.0 percent on SyntheticStates test, adjacent frames at 10 fps.')])],
                domain_evidence=[dict(requirement_id='R1', status='supported', rationale='Fixture patterns match documented domain.',
                    inspection_ids=refs, citations=[cite('Supports static sharp color patterns.')])],
                weights_status='available', weights_citations=[cite('Download weights.pt and run predict.py.')],
                inference_status='documented', inference_citations=[cite('Download weights.pt and run predict.py.')],
                license_status='permits_use', license_name='MIT', license_citations=[cite('Released under the MIT License.')],
                profile=[dict(aspect='use_case', statement='Temporal state model scored on SyntheticStates.', citation=cite('Temporal state model with downloadable checkpoint.'))],
                comparisons=[dict(repository_id=candidates[1-i]['repository_id'], requirement_ids=['R1'], benchmark_comparability='same_protocol',
                    conclusion='tradeoff',
                    rationale='Same synthetic protocol; prefer simpler integration.')],
                recent_alternatives_review='Both fixture alternatives released in 2025; equal scores.', research_limitations=[])
        self.payload['external_candidates'] = candidates
        second_requirement = deepcopy(self.payload['requirements'][0])
        second_requirement.update(id='R2', adequacy='sufficient', fact_or_event_needed='Source visibility')
        self.payload['requirements'].append(second_requirement)
        self.payload['requirement_plans'] = [dict(requirement_id='R1', status='test_external_candidates',
            first_candidate=dict(repository_id=candidates[0]['repository_id'], reason='Less adapter work',
                prerequisite_conditions=['Build a frame adapter'], validation_test='Check transitions on a short clip'),
            fallback_candidates=[dict(repository_id=candidates[1]['repository_id'], reason='Alternative temporal model',
                prerequisite_conditions=[], validation_test='Check transitions on the same clip',
                switch_trigger='First model misses a visible transition')], current_tools=['source_inspection'],
            complementary_tools=[dict(requirement_id='R2', current_tool='source_inspection', repository_id=None,
                purpose='Check visibility independently')], comparison_summary='Test simpler integration first.',
            unresolved_gaps=['Accuracy is untested']),
            dict(requirement_id='R2', status='use_current_tools', first_candidate=None, fallback_candidates=[],
                current_tools=['source_inspection'], complementary_tools=[],
                comparison_summary='Visible source frames suffice.', unresolved_gaps=[])]
        complete_workflow(self.payload, self.root)

    def check_plan(self, payload):
        validate_plans(ProbeReport.model_validate(payload))

    def test_unverified_candidate_saved_before_research_and_drives_verification(self):
        queue = CandidateQueue(self.root)
        result = queue.add([dict(name='SpatialTrack-X', aliases=['SpatialTrack'],
            requirement_ids=['R1'], reason='A recalled temporal model worth investigating.')])
        self.assertEqual(result['next_model'], 'SpatialTrack-X')
        self.assertEqual(result['pending_models'], ['SpatialTrack-X'])
        lead = queue.draft()['discovery_leads'][-1]
        self.assertIsNone(lead['source_url'])
        self.assertIsNone(lead['source_quote'])
        workflow = ResearchWorkflow(self.root)
        workflow.advance('verify')
        state = json.loads((self.root / 'probe_workflow.json').read_text())
        self.assertEqual(state['discovery_candidates'][-1]['name'], 'SpatialTrack-X')
        with self.assertRaisesRegex(ValueError, 'follow the upstream lead'):
            workflow.advance('select')
        with self.assertRaisesRegex(ValueError, 'candidate was dropped'):
            queue.validate(ProbeReport.model_validate(self.payload).discovery_leads)
        # Honest failed investigation is allowed, but must actually query this name/alias.
        query = 'SpatialTrack official model benchmark and weights'
        with patch('research.search_backend', side_effect=RuntimeError('No results found.')):
            ProbeResearch(self.root).web_search(query, 'object_state')
        draft = ReportDraft(self.root, ProbeReport, save_report)
        lead.update(status='unresolved', upstream_queries=[query], finding='The named upstream search failed.')
        draft.patch(['discovery_leads', len(self.payload['discovery_leads'])], lead)
        draft.patch(['remaining_gaps'], ['SpatialTrack-X source could not be verified.'])
        self.assertEqual(queue.read()['pending_models'], [])
        workflow.advance('select')
        result = validate_report(draft.load(), self.root)
        self.assertEqual(result['research_coverage']['status'], 'incomplete')
        self.assertEqual(result['report']['discovery_leads'][-1]['name'], 'SpatialTrack-X')

    def test_discovery_queue_is_uncapped_and_cannot_be_removed_before_handoff(self):
        queue = CandidateQueue(self.root)
        queue.add([dict(name=f'NewModel-{i}', requirement_ids=['R1'], reason='Investigate temporal fit.') for i in range(5)])
        self.assertEqual(len(queue.read()['pending_models']), 5)
        draft = ReportDraft(self.root, ProbeReport, save_report)
        draft.patch(['discovery_leads'], self.payload['discovery_leads'])
        with self.assertRaisesRegex(ValueError, 'candidate was dropped'):
            ResearchWorkflow(self.root).advance('verify')

    def test_generic_search_cannot_close_a_named_candidate(self):
        queue = CandidateQueue(self.root)
        queue.add([dict(name='SpatialTrack-X', requirement_ids=['R1'], reason='Investigate temporal fit.')])
        payload = queue.draft()
        payload['discovery_leads'][-1].update(status='unresolved',
            upstream_queries=[payload['search_briefs'][0]['queries'][0]])
        payload['remaining_gaps'] = ['Upstream source unknown.']
        with self.assertRaisesRegex(ValueError, 'targeted upstream search'):
            validate_report(payload, self.root)

    def test_quality_assessments_wait_for_saved_list_handoff(self):
        ResearchWorkflow(self.root).advance('discover')
        draft = ReportDraft(self.root, ProbeReport, save_report)
        with self.assertRaisesRegex(ValueError, 'enter stage verify'):
            draft.patch(['external_candidates'], self.payload['external_candidates'])
        ResearchWorkflow(self.root).advance('verify')
        self.assertEqual(draft.patch(['external_candidates'], self.payload['external_candidates'])['status'], 'draft_saved')

    def test_research_requires_assessment_and_ordered_checkpoints(self):
        (self.root / 'probe_workflow.json').unlink()
        workflow = ResearchWorkflow(self.root)
        browser = ProbeResearch(self.root); browser.workflow = workflow
        with patch('research.search_backend') as backend:
            with self.assertRaisesRegex(ValueError, 'Assess the video'):
                browser.web_search('temporal model benchmark', 'object_state')
            backend.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'discover checkpoint'):
            workflow.advance('verify')
        with self.assertRaisesRegex(ValueError, 'probe_research_stage'):
            validate_report(self.payload, self.root)
        workflow.advance('discover')
        workflow.advance('verify')
        workflow.advance('select')
        validate_report(self.payload, self.root)

    def test_discovery_lead_cannot_be_dropped_or_left_pending(self):
        for change in ('drop', 'pending'):
            payload = deepcopy(self.payload)
            if change == 'drop':
                payload['discovery_leads'].pop()
                message = 'candidate was dropped'
            else:
                payload['discovery_leads'][0]['status'] = 'pending'
                message = 'follow the upstream lead'
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                validate_report(payload, self.root)

    def test_missing_downstream_weights_does_not_close_an_unresearched_upstream(self):
        payload = deepcopy(self.payload)
        # Named in another project, but no original repository/search was investigated.
        lead = dict(payload['discovery_leads'][0], name='Upstream temporal model',
            repository_id=None, status='unresolved', upstream_queries=[],
            finding='The downstream fine-tuned weights are unavailable.')
        payload['discovery_leads'].append(lead)
        CandidateQueue(self.root).add([dict(name=lead['name'], requirement_ids=lead['requirement_ids'], reason=lead['finding'])])
        with self.assertRaisesRegex(ValueError, 'targeted upstream search'):
            validate_report(payload, self.root)
        lead['upstream_queries'] = ['Upstream temporal model official weights benchmark']
        with self.assertRaisesRegex(ValueError, 'actually attempted'):
            validate_report(payload, self.root)
        with patch('research.search_backend', side_effect=RuntimeError('No results found.')):
            ProbeResearch(self.root).web_search(lead['upstream_queries'][0], 'object_state')
        payload['remaining_gaps'] = ['Upstream source could not yet be located.']
        result = validate_report(payload, self.root)
        self.assertEqual(result['research_coverage']['status'], 'incomplete')

    def test_failed_discovery_cannot_be_reported_as_no_suitable_model(self):
        browser = ProbeResearch(self.root)
        with patch('research.search_backend', side_effect=RuntimeError('No results found.')):
            browser.web_search(self.payload['search_briefs'][0]['queries'][0], 'object_state')
        for candidate in self.payload['external_candidates']:
            candidate['decision'] = 'insufficient_documentation'
        self.payload['remaining_gaps'] = ['General discovery is incomplete.']
        plan = self.payload['requirement_plans'][0]
        plan.update(status='no_suitable_candidate', first_candidate=None, fallback_candidates=[])
        with self.assertRaisesRegex(ValueError, 'research_incomplete'):
            validate_report(self.payload, self.root)
        plan['status'] = 'research_incomplete'
        self.assertEqual(validate_report(self.payload, self.root)['research_coverage']['status'], 'incomplete')

    def test_dominated_model_excluded_but_documented_tradeoff_allowed(self):
        first, other = self.payload['external_candidates']
        other['quality']['benchmarks'][0]['value'] = 96.0
        citation = other['quality']['benchmarks'][0]['citations'][0]
        citation['quote'] = citation['quote'].replace('95.0', '96.0')
        browser = ProbeResearch(self.root); data = browser._read()
        data['documents'][citation['document_id']]['content'] = data['documents'][citation['document_id']]['content'].replace('95.0', '96.0')
        browser._save(data)
        first['quality']['comparisons'][0]['conclusion'] = 'alternative_dominates'
        with self.assertRaisesRegex(ValueError, 'dominates'):
            validate_report(self.payload, self.root)
        first['decision'] = 'reject'
        plan = self.payload['requirement_plans'][0]
        plan['first_candidate']['repository_id'] = other['repository_id']
        plan['fallback_candidates'] = []
        validate_report(self.payload, self.root)
        first['quality']['comparisons'][0]['benchmark_comparability'] = 'not_comparable'
        with self.assertRaisesRegex(ValueError, 'Dominance requires comparable'):
            validate_report(self.payload, self.root)

    def test_three_model_limit_counts_all_recommendations(self):
        # Four documented candidates remain in the audit, but only three may be kept.
        browser = ProbeResearch(self.root); data = browser._read()
        for suffix in ('third', 'fourth'):
            candidate = deepcopy(self.payload['external_candidates'][0])
            old_id = candidate['repository_id']; old_doc = candidate['citations'][0]['document_id']
            repo = browser._register(data, kind='github', repo_id='org/'+suffix,
                revision='a'*40, capability='object_state', url='https://github.com/org/'+suffix)
            new_doc = 'D' + suffix
            data['documents'][new_doc] = dict(data['documents'][old_doc], repository_id=repo['repository_id'])
            candidate = json.loads(json.dumps(candidate).replace(old_id, repo['repository_id']).replace(old_doc, new_doc))
            self.payload['external_candidates'].append(candidate)
            self.payload['discovery_leads'].append(dict(self.payload['discovery_leads'][0], name='org/'+suffix,
                repository_id=repo['repository_id'], source_document_id=new_doc, source_url=repo['url']))
        browser._save(data)
        CandidateQueue(self.root).add([dict(name=l['name'], requirement_ids=l['requirement_ids'], reason=l['finding'])
                                      for l in self.payload['discovery_leads']])
        with self.assertRaisesRegex(ValueError, 'at most three'):
            validate_report(self.payload, self.root)
        self.payload['external_candidates'][-1]['decision'] = 'reject'
        self.assertEqual(len(validate_report(self.payload, self.root)['report']['external_candidates']), 4)

    def test_ranked_report_provenance_and_readable_order(self):
        result = validate_report(self.payload, self.root)
        self.assertEqual(result['schema_version'], 4)
        self.assertEqual(result['probe_variant'], 'ranked')
        self.assertEqual(result['report']['external_candidates'][0]['repository']['revision'], 'a' * 40)
        text = runner.report_markdown({'question': 'What observations are needed?'}, result)
        self.assertLess(text.index('Testing priorities'), text.index('Video assessment'))
        self.assertLess(text.index('First candidate to test'), text.index('Fallback 1'))
        for item in ('org/first', 'org/fallback', 'Switch when:', 'Complementary tools:', 'R2: use_current_tools'):
            self.assertIn(item, text)

    def test_quality_gate_blocks_first_fallback_and_optional_complement(self):
        for role in ('first', 'fallback', 'complement'):
            for change in ('benchmarks', 'domain', 'weights', 'inference', 'license', 'comparisons', 'base_model_score'):
                payload = deepcopy(self.payload)
                candidate = payload['external_candidates'][0 if role == 'first' else 1]
                if role == 'complement':
                    payload['requirement_plans'][0]['fallback_candidates'] = []
                    payload['requirement_plans'][1]['complementary_tools'] = [dict(requirement_id='R1',
                        current_tool=None, repository_id=candidate['repository_id'], purpose='Optional independent cross-check')]
                q = candidate['quality']
                if change in ('benchmarks', 'comparisons'):
                    q[change] = []
                elif change == 'domain':
                    q['domain_evidence'][0]['status'] = 'mismatch'
                elif change == 'weights':
                    q['weights_status'] = 'unknown'
                elif change == 'inference':
                    q['inference_citations'] = []
                elif change == 'license':
                    q['license_status'] = 'none_found'; q['license_citations'] = []
                else:
                    q['benchmarks'][0]['applies_to_candidate'] = False
                with self.subTest(role=role, missing=change), self.assertRaisesRegex(ValueError, 'quality gate'):
                    validate_report(payload, self.root)

    def test_uncertain_footage_fit_allows_conditional_but_not_shortlist(self):
        """No benchmark matches these exact conditions: inference tests it on the video instead."""
        for decision, ok in (('conditional', True), ('shortlist', False)):
            payload = deepcopy(self.payload)
            for candidate in payload['external_candidates']:
                for fit in candidate['quality']['domain_evidence']:
                    fit['status'] = 'uncertain'
                candidate['decision'] = decision
            with self.subTest(decision=decision):
                if ok:
                    validate_report(payload, self.root)
                else:
                    with self.assertRaisesRegex(ValueError, 'choose conditional'):
                        validate_report(payload, self.root)

    def test_quality_citations_and_numeric_claims_are_verified(self):
        for field in ('release_quote', 'year', 'value', 'dataset', 'inspections', 'comparison'):
            payload = deepcopy(self.payload)
            q = payload['external_candidates'][0]['quality']
            if field == 'release_quote':
                q['release']['citation']['quote'] = 'Invented release in 2025.'
            elif field == 'year':
                q['release']['year'] = 2024
            elif field == 'value':
                q['benchmarks'][0]['value'] = 99.9
            elif field == 'dataset':
                q['benchmarks'][0]['dataset'] = 'InventedBenchmark'
            elif field == 'inspections':
                q['domain_evidence'][0]['inspection_ids'] = ['invented']
            else:
                q['comparisons'][0]['repository_id'] = 'invented'
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_report(payload, self.root)

    def test_unknown_release_metadata_allowed_for_all_recommendation_roles(self):
        for role in ('first', 'fallback', 'complement'):
            payload = deepcopy(self.payload)
            candidate = payload['external_candidates'][0 if role == 'first' else 1]
            candidate['quality']['release'] = dict(year=None, kind='unknown', citation=None)
            if role == 'complement':
                payload['requirement_plans'][0]['fallback_candidates'] = []
                payload['requirement_plans'][1]['complementary_tools'] = [dict(requirement_id='R1',
                    current_tool=None, repository_id=candidate['repository_id'], purpose='Independent cross-check')]
            with self.subTest(role=role):
                result = validate_report(payload, self.root)
                self.assertEqual(result['quality_policy_version'], 4)
                from model_quality import quality_for
                assessment = quality_for(candidate, 'R1')
                self.assertTrue(assessment['eligible'])
                self.assertTrue(assessment['metadata_warnings'])

    def test_whitespace_only_differences_accepted_in_all_citations(self):
        browser = ProbeResearch(self.root); data = browser._read()
        for doc in data['documents'].values():
            doc['content'] = doc['content'].replace(' ', '\n\t\u00a0')
        browser._save(data)
        result = validate_report(self.payload, self.root)
        self.assertEqual(len(result['report']['external_candidates']), 2)

    def test_errors_name_each_candidate_field_and_document(self):
        self.payload['external_candidates'][0]['citations'][0]['quote'] = 'Invented capability claim.'
        self.payload['external_candidates'][1]['quality']['weights_citations'][0]['quote'] = 'Invented weights claim.'
        with self.assertRaises(ValueError) as error:
            validate_report(self.payload, self.root)
        message = str(error.exception)
        for part in ('external_candidates[0].citations[0]', 'org/first', 'Dfirst',
                     'external_candidates[1].quality.weights_citations[0]', 'org/fallback', 'Dfallback'):
            self.assertIn(part, message)

    def test_changed_words_numbers_and_wrong_repository_still_rejected(self):
        for change in ('words', 'number', 'repository'):
            payload = deepcopy(self.payload)
            quote = payload['external_candidates'][0]['quality']['benchmarks'][0]['citations'][0]
            if change == 'words': quote['quote'] = quote['quote'].replace('test,', 'train,')
            elif change == 'number': quote['quote'] = quote['quote'].replace('95.0', '99.0')
            else: quote['document_id'] = 'Dfallback'
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, r'benchmarks\[0\].citations\[0\]'):
                validate_report(payload, self.root)

    def test_profile_is_cited_and_independent_of_the_current_video(self):
        for change in ('video', 'no_use_case', 'quote'):
            payload = deepcopy(self.payload)
            item = payload['external_candidates'][0]['quality']['profile'][0]
            if change == 'video': item['statement'] = 'Suits this clip and the current video lighting.'
            elif change == 'no_use_case': item['aspect'] = 'strength'
            else: item['citation']['quote'] = 'Temporal state model with no checkpoint.'
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, r'quality.profile'):
                validate_report(payload, self.root)

    def test_separate_table_headers_and_row_are_valid_benchmark_citations(self):
        browser = ProbeResearch(self.root); data = browser._read()
        doc = data['documents']['Dfirst']
        doc['content'] += '\nModel | SyntheticStates F1 (percent)\nSyntheticModel | 95.0\n'
        browser._save(data)
        self.payload['external_candidates'][0]['quality']['benchmarks'][0]['citations'] = [
            dict(document_id='Dfirst', quote=text, supports='Table heading or row') for text in
            ('Model | SyntheticStates F1 (percent)', 'SyntheticModel | 95.0')]
        validate_report(self.payload, self.root)

    def test_benchmark_names_ignore_quotes_and_punctuation_but_not_wording(self):
        browser = ProbeResearch(self.root); data = browser._read()
        data['documents']['Dfirst']['content'] += '\nSynthetic-Model (Ours, Step=1) | SyntheticStates | F1@4 | 95.0\n'
        browser._save(data)
        benchmark = self.payload['external_candidates'][0]['quality']['benchmarks'][0]
        benchmark['citations'] = [dict(document_id='Dfirst', supports='Table row',
                                       quote='Synthetic-Model (Ours, Step=1) | SyntheticStates | F1@4 | 95.0')]
        # Stored with stray JSON quotation marks and different hyphenation/spacing; the
        # same-protocol comparison with the other candidate's F1 benchmark still holds.
        benchmark.update(metric='"F1"', dataset='"SyntheticStates"', evaluated_model='"Synthetic Model (Ours, Step=1)"')
        validate_report(self.payload, self.root)
        benchmark['dataset'] = 'OtherDataset'
        with self.assertRaisesRegex(ValueError, "dataset value 'OtherDataset' does not occur"):
            validate_report(self.payload, self.root)

    def test_unverified_candidate_retained_without_recommendation(self):
        for candidate in self.payload['external_candidates']:
            candidate['quality']['benchmarks'] = []
            candidate['quality']['comparisons'][0]['benchmark_comparability'] = 'unknown'
            candidate['decision'] = 'insufficient_documentation'
        self.payload['requirement_plans'][0].update(status='no_suitable_candidate', first_candidate=None, fallback_candidates=[])
        result = validate_report(self.payload, self.root)
        self.assertEqual(len(result['report']['external_candidates']), 2)
        self.assertEqual(result['quality_policy_version'], 4)

    def test_incompatible_benchmark_protocols_cannot_be_compared_as_equal(self):
        self.payload['external_candidates'][0]['quality']['benchmarks'][0]['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'Same-protocol'):
            validate_report(self.payload, self.root)

    def test_unranked_cannot_bypass_quality_gate(self):
        from report import validate_report as validate_unranked
        payload = deepcopy(self.payload)
        payload.pop('requirement_plans')
        payload.pop('deciding_observations')
        payload['external_candidates'][0]['quality']['benchmarks'] = []
        for candidate in payload['external_candidates']:
            candidate['quality']['comparisons'][0]['benchmark_comparability'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'quality gate'):
            validate_unranked(payload, self.root)

    def test_legacy_export_cannot_present_selections_as_recommendations(self):
        result = validate_report(self.payload, self.root)
        result.update(index=1, status='complete', video_path='input.mp4', source_task='general', question='Fixture')
        result.pop('quality_policy_version')
        result['schema_version'] = 2
        view = runner.base.model_view([result])
        plan = view['questions'][0]['testing_plan'][0]
        self.assertIsNone(plan['first_model'])
        self.assertEqual(plan['fallback_models'], [])
        self.assertEqual(len(plan['unverified_models']), 2)
        self.assertEqual(plan['status'], 'quality_research_required')
        self.assertFalse(view['questions'][0]['quality_checked'])
        self.assertNotIn('repository_id', json.dumps(view))

    def test_exactly_one_plan_per_requirement(self):
        for ids in (['R1'], ['R1', 'R1'], ['R1', 'R9']):
            with self.subTest(ids=ids):
                payload = deepcopy(self.payload)
                payload['requirement_plans'] = [dict(deepcopy(payload['requirement_plans'][0]), requirement_id=i) for i in ids]
                with self.assertRaisesRegex(ValueError, 'exactly one'):
                    self.check_plan(payload)

    def test_first_choice_required_and_fallbacks_unique(self):
        payload = deepcopy(self.payload)
        payload['requirement_plans'][0]['first_candidate'] = None
        with self.assertRaisesRegex(ValueError, 'first candidate'):
            self.check_plan(payload)
        payload = deepcopy(self.payload)
        payload['requirement_plans'][0]['fallback_candidates'][0]['repository_id'] = payload['external_candidates'][0]['repository_id']
        with self.assertRaisesRegex(ValueError, 'distinct'):
            self.check_plan(payload)
        del payload['requirement_plans'][0]['fallback_candidates'][0]['switch_trigger']
        with self.assertRaises(ValidationError):
            self.check_plan(payload)

    def test_rejected_unassessed_or_wrong_requirement_candidates_blocked(self):
        for decision in ('reject', 'insufficient_documentation'):
            payload = deepcopy(self.payload)
            payload['external_candidates'][0]['decision'] = decision
            with self.assertRaisesRegex(ValueError, 'shortlist or conditional'):
                self.check_plan(payload)
        for repository_id in ('invented', self.payload['external_candidates'][0]['repository_id']):
            payload = deepcopy(self.payload)
            payload['requirement_plans'][1].update(status='test_external_candidates',
                first_candidate=dict(payload['requirement_plans'][0]['first_candidate'], repository_id=repository_id))
            with self.assertRaisesRegex(ValueError, 'assessed for'):
                self.check_plan(payload)

    def test_no_winner_is_valid_but_cannot_hide_a_selection(self):
        plan = self.payload['requirement_plans'][0]
        plan['status'] = 'no_suitable_candidate'
        with self.assertRaisesRegex(ValueError, 'cannot select'):
            self.check_plan(self.payload)
        plan.update(first_candidate=None, fallback_candidates=[], comparison_summary='No defensible candidate found.')
        self.payload['external_candidates'] = []
        for lead in self.payload['discovery_leads']:
            lead.update(status='ruled_out', finding='Inspected documentation does not satisfy the required capability.')
        result = validate_report(self.payload, self.root)
        self.assertEqual(result['report']['requirement_plans'][0]['status'], 'no_suitable_candidate')

    def test_current_tools_and_complements_checked(self):
        payload = deepcopy(self.payload)
        payload['requirement_plans'][0].update(status='use_current_tools', first_candidate=None, fallback_candidates=[])
        with self.assertRaisesRegex(ValueError, 'assessed as sufficient'):
            self.check_plan(payload)
        for mutation in ({'requirement_id': 'R9'}, {'current_tool': 'invented'},
                         {'repository_id': self.payload['external_candidates'][0]['repository_id']},
                         {'current_tool': None}):
            payload = deepcopy(self.payload)
            payload['requirement_plans'][0]['complementary_tools'][0].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.check_plan(payload)

    def test_cross_requirement_external_complement(self):
        candidate = self.payload['external_candidates'][1]
        candidate['requirement_ids'].append('R2')
        candidate['quality']['domain_evidence'].append(dict(deepcopy(candidate['quality']['domain_evidence'][0]), requirement_id='R2'))
        candidate['quality']['benchmarks'][0]['requirement_ids'].append('R2')
        other = self.payload['external_candidates'][0]
        other['requirement_ids'].append('R2')
        other['quality']['domain_evidence'].append(dict(deepcopy(other['quality']['domain_evidence'][0]), requirement_id='R2'))
        other['quality']['benchmarks'][0]['requirement_ids'].append('R2')
        candidate['quality']['comparisons'][0]['requirement_ids'].append('R2')
        self.payload['requirement_plans'][0]['complementary_tools'] = [dict(
            requirement_id='R2', current_tool=None, repository_id=candidate['repository_id'], purpose='Independent cue')]
        self.check_plan(self.payload)
        candidate['decision'] = 'reject'
        with self.assertRaisesRegex(ValueError, 'shortlist or conditional'):
            self.check_plan(self.payload)

    def test_original_evidence_and_citation_gates_still_apply(self):
        self.payload['external_candidates'][0]['citations'][0]['quote'] = 'Invented performance statement'
        with self.assertRaisesRegex(ValueError, 'Citation must quote'):
            validate_report(self.payload, self.root)
        self.payload['external_candidates'][0]['citations'][0]['quote'] = 'Temporal state model with downloadable checkpoint.'
        self.payload['requirements'][0]['inspection_ids'] = ['invented']
        with self.assertRaisesRegex(ValueError, 'Inspection reference'):
            validate_report(self.payload, self.root)

    def test_v2_deciding_observations_required(self):
        payload = deepcopy(self.payload); payload.pop('deciding_observations')
        with self.assertRaises(ValidationError):
            validate_report(payload, self.root)
        payload['deciding_observations'] = []
        with self.assertRaises(ValidationError):
            validate_report(payload, self.root)

    def test_v2_models_only_for_observations_a_model_measures_better(self):
        frames_only = [dict(self.payload['deciding_observations'][0], measured_best_by='answering_agent_frames')]
        payload = deepcopy(self.payload); payload['deciding_observations'] = frames_only
        with self.assertRaisesRegex(ValueError, 'deciding_observations'):
            self.check_plan(payload)
        # Selecting nothing is valid when looking at frames decides the answer.
        payload['requirement_plans'][0].update(status='no_suitable_candidate', first_candidate=None, fallback_candidates=[])
        self.check_plan(payload)
        # An external complement is a selection too.
        payload['requirement_plans'][1]['complementary_tools'] = [dict(requirement_id='R1', current_tool=None,
            repository_id=payload['external_candidates'][0]['repository_id'], purpose='Dense state labels')]
        with self.assertRaisesRegex(ValueError, 'deciding_observations'):
            self.check_plan(payload)

    def test_v2_guidance_and_report_carry_deciding_observations(self):
        from ranked_report import GUIDANCE
        for phrase in ('deciding_observations', 'Whisper', 'vision-language', 'select no model'):
            self.assertIn(phrase, GUIDANCE)
        result = validate_report(self.payload, self.root)
        self.assertEqual(result['report']['deciding_observations'][0]['measured_best_by'], 'specialised_model')
        text = runner.report_markdown({'question': 'What observations are needed?'}, result)
        self.assertIn('Observations that decide the answer', text)

    def test_v2_answering_agent_tools_are_current_tools(self):
        payload = deepcopy(self.payload)
        payload['requirements'][1]['current_tools'] = ['answering_model_vision']
        payload['requirement_plans'][1]['current_tools'] = ['answering_model_vision']
        payload['requirement_plans'][0]['complementary_tools'] = [dict(requirement_id='R2',
            current_tool='answering_model_vision', repository_id=None, purpose='Look at the frames')]
        result = validate_report(payload, self.root)
        self.assertEqual(result['report']['requirements'][1]['current_tools'], ['answering_model_vision'])
        self.assertEqual(result['report']['requirement_plans'][1]['current_tools'], ['answering_model_vision'])
        payload['requirements'][1]['current_tools'] = ['invented_tool']
        with self.assertRaisesRegex(ValueError, 'current_tools'):
            validate_report(payload, self.root)

    def test_v2_inventory_conditional_shell_and_speech(self):
        from ranked_report import current_catalog
        self.assertIn('answering_model_vision', current_catalog({}))
        self.assertNotIn('agent_shell', current_catalog({}))
        self.assertNotIn('speech_transcription', current_catalog({}))
        shell = current_catalog({'VR_DEEPSEEK_PATCH': '/x/deepseek_shell.patch.yml'})
        self.assertIn('agent_shell', shell); self.assertNotIn('speech_transcription', shell)
        whisper = current_catalog({'VR_PROMPT_EXTRA_FILE': '/x/video_index_environment.txt'})
        self.assertIn('speech_transcription', whisper); self.assertIn('agent_shell', whisper)
        self.assertIn('sam3', whisper)

    def test_v2_live_catalog_unchanged_in_fresh_process(self):
        code = ('import sys, json; from pathlib import Path; tools = Path(sys.argv[1]).parent\n'
                'sys.path[:0] = [str(tools / "video_mcp_probe"), str(tools / "video_mcp_v2"), sys.argv[1]]\n'
                'import report; before = id(report.CATALOG); snapshot = json.dumps(report.CATALOG, sort_keys=True)\n'
                'import ranked_report\n'
                'assert report.CATALOG is ranked_report.BASE_CATALOG and id(report.CATALOG) == before\n'
                'assert json.dumps(report.CATALOG, sort_keys=True) == snapshot\n'
                'assert "answering_model_vision" not in report.CATALOG\n'
                'assert "answering_model_vision" in ranked_report.CATALOG\n'
                'print(sorted(report.CATALOG))')
        env = {k: v for k, v in __import__('os').environ.items() if k in ('PATH', 'HOME', 'LANG')}
        env['VR_PROMPT_EXTRA_FILE'] = 'x'
        done = subprocess.run([sys.executable, '-c', code, str(RANKED)], cwd=RANKED, env=env,
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(eval(done.stdout.strip().splitlines()[-1]), ['audio_candidates', 'codec_motion',
            'custom_model_builder', 'd4rt', 'event_ledger', 'sam3', 'source_inspection',
            'standard_specialist_adapters', 'track_query'])

    def test_v2_server_catalog_lists_answering_agent_tools(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('_ranked_v5_server', RANKED / 'server.py')
        ranked_server = importlib.util.module_from_spec(spec); spec.loader.exec_module(ranked_server)
        server = ranked_server.create_server(self.root)
        async def call():
            return await server.call_tool('probe_catalog', {})
        result = asyncio.run(call())
        text = json.dumps(result, default=str)
        self.assertIn('answering_model_vision', text)
        self.assertIn('source_inspection', text)

    def test_old_report_and_answer_fields_rejected(self):
        payload = deepcopy(self.payload); payload.pop('requirement_plans')
        with self.assertRaises(ValidationError):
            validate_report(payload, self.root)
        self.payload['answer'] = 4
        with self.assertRaises(ValidationError):
            validate_report(self.payload, self.root)

    def test_gold_excluded_from_ranked_prompt(self):
        (self.root / 'vstat_qa_clean.json').write_text(json.dumps({'data': {'general': [dict(
            video_path='input.mp4', question='Which motion occurs?', choices=[], answer_type='numeric',
            source_task='general', answer='GOLD_SENTINEL')]}}))
        row = runner.base.select_questions(self.root)[0]
        text = runner.base.prompt_for(row)
        self.assertNotIn('GOLD_SENTINEL', text)
        self.assertIn('RANKED TESTING PLAN', text)
        self.assertIn('DO NOT ANSWER', text)

    def test_mixed_version_resume_blocked_before_preflight(self):
        out = self.root / 'results'; out.mkdir()
        (out / 'reports.jsonl').write_text(json.dumps({'key': 'old', 'status': 'complete', 'schema_version': 1}) + '\n')
        with patch.object(runner, '_base_run') as launch:
            with self.assertRaisesRegex(ValueError, 'new TAG'):
                runner.run([], self.root, out, 3, 1)
            launch.assert_not_called()

    def test_dry_run_returns_before_model_or_subprocess_calls(self):
        row = dict(index=1, key='k1', question='Which motion occurs?', choices=[],
                   answer_type='numeric', source_task='general', video_path='input.mp4')
        with (patch.dict(runner.base.os.environ, {'DRY_RUN': '1', 'TAG': 'offline_ranked_dryrun'}, clear=True),
              patch.object(runner.base, 'select_questions', return_value=[row]),
              patch.object(runner.base, 'run', side_effect=AssertionError('Must not launch evaluation')) as launch,
              patch.object(runner.base.subprocess, 'run', side_effect=AssertionError('Must not spawn preflight')),
              patch.object(runner.base.subprocess, 'Popen', side_effect=AssertionError('Must not spawn model')),
              patch('builtins.print') as printed):
            runner.base.main()
            launch.assert_not_called()
            self.assertTrue(any('3 workers' in str(call) for call in printed.call_args_list))

    def test_runner_uses_ranked_server_and_skips_completed(self):
        row = dict(index=1, key='k1', question='Which motion occurs?', choices=[],
                   answer_type='numeric', source_task='general', video_path='input.mp4')
        out = self.root / 'results'; out.mkdir()
        fixture = self
        class FakeProcess:
            pid = 123456789
            def __init__(self, command, *, cwd, env, **kwargs):
                fixture.assertEqual(env['VR_VIDEO_TOOL_DIR'], str(RANKED))
                fixture.assertEqual(env['DSH_HOME'], str(RANKED / 'dsh_home'))
                fixture.assertIn('RANKED TESTING PLAN', command[-1])
                for name in ('video_evidence.json', 'probe_inspections.json', 'model_repositories.json', 'probe_workflow.json', 'candidate_models.json'):
                    shutil.copy2(fixture.root / name, cwd / name)
                shutil.copytree(fixture.root / 'video_evidence_images', cwd / 'video_evidence_images')
                (cwd / 'probe_report.json').write_text(json.dumps({'report': fixture.payload}))
            def wait(self, timeout=None):
                return 0
        with (patch.object(runner.base.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'config', '')),
              patch.object(runner.base, 'verify'), patch.object(runner.base, 'preserve_sessions', return_value=[]),
              patch.object(runner.base.subprocess, 'Popen', FakeProcess)):
            runner.run([row], self.root, out, 3, 1)
            runner.run([row], self.root, out, 3, 1)
        records = [json.loads(s) for s in (out / 'reports.jsonl').read_text().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(json.loads((out / 'reports.json').read_text()), records)
        models = json.loads((out / 'models.json').read_text())
        self.assertEqual([x['model'] for x in models['unique_models']], ['org/fallback', 'org/first'])
        self.assertEqual(models['questions'][0]['testing_plan'][0]['first_model']['model'], 'org/first')
        self.assertEqual(models['questions'][0]['testing_plan'][0]['fallback_models'][0]['model'], 'org/fallback')
        self.assertEqual(len(models['questions'][0]['shortlisted_models']), 2)
        self.assertEqual(models['questions'][0]['discovery_leads'][0]['name'], 'org/first')
        self.assertEqual(models['questions'][0]['research_coverage']['status'], 'documented_search_completed')
        self.assertNotIn('repository_id', json.dumps(models))
        self.assertEqual(records[0]['status'], 'complete', records)
        self.assertEqual(records[0]['schema_version'], 4)
        self.assertIn('Testing priorities', (Path(records[0]['trace_dir']) / 'report.md').read_text())

    def test_actual_mcp_schema_and_submission(self):
        async def check():
            params = StdioServerParameters(command=sys.executable,
                args=[str(RANKED / 'server.py'), '--workspace', str(self.root)])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    catalog = await session.call_tool('probe_catalog', {})
                    catalog = json.loads(next(c.text for c in catalog.content if c.type == 'text'))
                    self.assertNotIn('domains', catalog)   # v5: free-text domains, no preset list shown
                    self.assertIn('temporal_grounding', catalog['capabilities'])
                    self.assertIn('other', catalog['capabilities'])
                    self.assertIn('first_person', catalog['footage_types'])
                    self.assertIn('domain_search', catalog)
                    self.assertIn('small_fast_object_tracking', catalog['capabilities'])
                    self.assertIn('ball_tracking', catalog['capabilities'])
                    self.assertEqual({t.name for t in tools}, {'probe_catalog', 'video_info', 'video_frames',
                        'model_repository_search', 'model_repository_files', 'model_repository_read',
                        'model_repository_follow', 'web_search', 'web_read', 'model_repository_open', 'document_read', 'document_search', 'document_links', 'probe_report_read', 'probe_report_patch', 'probe_research_stage', 'probe_candidates_add', 'probe_candidates_read', 'submit_probe_report', 'custom_recipe_search', 'footage_type_create'})
                    schema = next(t for t in tools if t.name == 'submit_probe_report').inputSchema
                    self.assertIn('requirement_plans', json.dumps(schema))
                    self.assertTrue((await session.call_tool('model_builder_submit', {})).isError)
                    for args in ({'count': 6}, {'mode': 'sequence', 'count': 3}):
                        self.assertFalse((await session.call_tool('video_frames', args)).isError)
                    for stage in ('discover', 'verify', 'select'):
                        checkpoint = await session.call_tool('probe_research_stage', {'stage': stage})
                        self.assertFalse(checkpoint.isError, checkpoint)
                    unranked = deepcopy(self.payload); unranked.pop('requirement_plans')
                    self.assertTrue((await session.call_tool('submit_probe_report', {'report': unranked})).isError)
                    saved = await session.call_tool('submit_probe_report', {'report': self.payload})
                    self.assertFalse(saved.isError, saved)
                    self.assertEqual(json.loads((self.root / 'probe_report.json').read_text())['schema_version'], 4)
        asyncio.run(check())


if __name__ == '__main__':
    unittest.main()
