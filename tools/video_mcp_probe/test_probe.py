"""Offline checks of the probe boundary, provenance, and gold-free prompt path."""
import asyncio
import base64
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

PROBE = Path(__file__).resolve().parent
V2 = PROBE.parent / 'video_mcp_v2'
sys.path[:0] = [str(PROBE), str(V2)]
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_v2 import Fixture
from research import ProbeResearch
from report import ProbeReport, validate_report
from report import save_report
from report_draft import ReportDraft
from probe_recovery import recover_draft, restore_research, select_recovery
from pydantic import ValidationError
from test_workflow_helpers import complete_workflow

spec = importlib.util.spec_from_file_location('requirements_probe',
    PROBE.parents[1] / 'scripts/evaluation/inference/requirements_probe.py')
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)


class ProbeTests(Fixture):
    def setUp(self):
        super().setUp()
        shutil.copy2(self.root / 'clip.mp4', self.root / 'input.mp4')
        refs = []
        for metadata, jpeg in self.inspector.inspect_frames('input.mp4', frame_indices=[0, 8, 19]):
            refs.append(self.evidence.register('input.mp4', 'video_frames', metadata, jpeg)['inspection_id'])
        (self.root / 'probe_inspections.json').write_text(json.dumps({'overview': True, 'detail': True}))
        self.payload = {
            'video_assessment': dict(domain='general', domain_evidence='Synthetic color test pattern.',
                image_quality='Sharp pattern', camera_and_cuts='Static camera', target_visibility='Visible',
                temporal_resolution='10 fps', inspection_ids=refs, limits_of_inspection='Sampled frames only'),
            'question_semantics': 'Determine required motion observations without counting events.',
            'ambiguities': ['Definition of a change'],
            'requirements': [dict(id='R1', fact_or_event_needed='Temporal changes in the pattern',
                operational_definition='Compare adjacent source frames', required_precision='Per source frame',
                depends_on=[], current_tools=['source_inspection'], adequacy='sufficient',
                adequacy_reason='Changes are visibly distinguishable', inspection_ids=refs,
                failure_modes=['Sparse sampling misses changes'], validation_test='Inspect continuous frames',
                capabilities=['object_state'], combination='')],
            'external_candidates': [], 'research_summary': 'Existing tools likely adequate; no external model needed.',
            'remaining_gaps': [], 'proposed_workflow': ['Inspect successive frames and associate stable identities.'],
            'feasibility': 'likely_with_current_tools'}
        complete_workflow(self.payload, self.root)

    def test_report_accepts_requirements_without_answer(self):
        result = validate_report(self.payload, self.root)
        self.assertEqual(result['mode'], 'requirements_probe')
        self.assertNotIn('answer', result['report'])
        for field in ('answer', 'prediction', 'final_count'):
            invalid = deepcopy(self.payload); invalid[field] = 4
            with self.assertRaises(ValidationError):
                ProbeReport.model_validate(invalid)

    def test_patching_a_missing_parent_explains_instead_of_key_error(self):
        import tempfile
        with tempfile.TemporaryDirectory() as fresh:
            draft = ReportDraft(fresh, ProbeReport, save_report)
            with self.assertRaisesRegex(ValueError, "does not exist in the draft yet"):
                draft.patch(['video_assessment', 'summary'], 'x')
            with self.assertRaisesRegex(ValueError, "not in the draft yet"):
                draft.read(['requirements', 0])
            draft.patch(['video_assessment'], {})
            self.assertEqual(draft.patch(['video_assessment', 'summary'], 'x')['status'], 'draft_saved')

    def test_incremental_draft_repair_preserves_remainder_and_runs_full_gate(self):
        draft = ReportDraft(self.root, ProbeReport, save_report)
        for key, value in self.payload.items():
            draft.patch([key], value)
        draft.patch(['requirements', 0, 'inspection_ids'], ['invented'])
        with self.assertRaisesRegex(ValueError, 'Draft retained'):
            draft.submit()
        self.assertFalse((self.root / 'probe_report.json').exists())
        self.assertEqual(draft.read(['requirements', 0])['value']['inspection_ids'], ['invented'])
        draft.patch(['requirements', 0, 'inspection_ids'], self.payload['requirements'][0]['inspection_ids'])
        self.assertEqual(draft.load(), self.payload)
        self.assertEqual(draft.submit()['status'], 'recorded')
        draft.patch(['requirements', 0, 'inspection_ids'], ['invented'])
        self.assertFalse((self.root / 'probe_report.json').exists())

    def test_full_rejected_submission_saved_without_strengthening_claims(self):
        invalid = deepcopy(self.payload)
        invalid['requirements'][0]['adequacy'] = 'uncertain'
        draft = ReportDraft(self.root, ProbeReport, save_report)
        with self.assertRaisesRegex(ValueError, 'Research the capability'):
            draft.submit(ProbeReport.model_validate(invalid))
        self.assertEqual(draft.load(), invalid)
        self.assertFalse((self.root / 'probe_report.json').exists())
        with self.assertRaises(ValueError): draft.patch(['answer'], 4)
        with self.assertRaises(ValueError): draft.patch(['requirements', -1], {})

    def test_recover_submitted_draft_without_using_malformed_attempts(self):
        from compression import zstd
        trace = self.root / 'old-trace'; trace.mkdir()
        entries = [dict(type='tool/call', seq=10, data=dict(name='mcp__video__submit_probe_report',
            arguments=json.dumps({'report': self.payload}))),
            dict(type='assistant/attempt', seq=11, data={'unparseable': '{"report": ...'})]
        (trace / 'session-test.jsonl.zstd').write_bytes(zstd.compress('\n'.join(map(json.dumps, entries)).encode()))
        recovered, provenance = recover_draft(trace)
        self.assertEqual(recovered, self.payload)
        self.assertEqual(provenance['event_seq'], 10)
        (trace / 'workspace').mkdir()
        for name in ('video_evidence.json', 'probe_inspections.json', 'probe_workflow.json', 'candidate_models.json'):
            shutil.copy2(self.root / name, trace / 'workspace' / name)
        shutil.copytree(self.root / 'video_evidence_images', trace / 'workspace/video_evidence_images')
        (trace / 'workspace/probe_research_policy.json').write_text('{"version":1}')
        destination = self.root / 'restored'; destination.mkdir()
        shutil.copy2(self.root / 'input.mp4', destination / 'input.mp4')
        result = restore_research(trace, destination)
        self.assertFalse(result['validated'])
        self.assertFalse((destination / 'probe_report.json').exists())
        draft = json.loads((destination / 'probe_report_draft.json').read_text())
        self.assertEqual(draft, self.payload)
        self.assertEqual(validate_report(draft, destination)['mode'], 'requirements_probe')
        (destination / 'input.mp4').write_bytes(b'changed source')
        with self.assertRaisesRegex(ValueError, 'current video'):
            restore_research(trace, destination)

    def test_recovery_matches_exact_question_and_failed_attempt(self):
        out = self.root / 'results'; trace = out / 'traces/one/attempt'; trace.mkdir(parents=True)
        row = {'key': 'selected'}
        record = {'status': 'failed', 'key': 'selected', 'trace_dir': str(trace)}
        path = out / 'reports.jsonl'; path.write_text(json.dumps(record)+'\n')
        self.assertEqual(select_recovery(out, [row], trace), trace.resolve())
        self.assertEqual(select_recovery(out, [row], 'latest'), trace.resolve())
        with self.assertRaises(ValueError): select_recovery(out, [{'key':'different'}], trace)
        with self.assertRaises(ValueError): select_recovery(out, [row, row], trace)
        record['status']='complete'; path.write_text(json.dumps(record)+'\n')
        with self.assertRaises(ValueError): select_recovery(out, [row], trace)

    def test_missing_evidence_or_unknown_inspection_rejected(self):
        self.payload['requirements'][0]['inspection_ids'] = ['invented']
        with self.assertRaisesRegex(ValueError, 'Inspection reference'):
            validate_report(self.payload, self.root)

    def test_missing_detail_rejected(self):
        (self.root / 'probe_inspections.json').write_text('{"overview":true,"detail":false}')
        with self.assertRaisesRegex(ValueError, 'sequence or crop'):
            validate_report(self.payload, self.root)

    def test_unmet_requirement_requires_research_and_search_errors_are_retained(self):
        self.payload['requirements'][0]['adequacy'] = 'uncertain'
        with self.assertRaisesRegex(ValueError, 'Research the capability'):
            validate_report(self.payload, self.root)
        browser = ProbeResearch(self.root)
        with patch.object(browser, '_request_json', side_effect=RuntimeError('rate limited')):
            result = browser.search('object_state', source='github')
        self.assertEqual(result['search']['errors'][0]['source'], 'github')
        with self.assertRaisesRegex(ValueError, 'search_briefs'):
            validate_report(self.payload, self.root)

    def test_capability_search_rejects_question_and_accepts_free_text_domains(self):
        browser = ProbeResearch(self.root)
        with self.assertRaises(ValueError):
            browser.search('How many returns in volleyball-0002?', 'general')
        with patch.object(browser, '_request_json', return_value={'items': []}) as request:
            browser.search('small_fast_object_tracking', 'indoor inspection', 'github')
            indoor = request.call_args.args[0]
            browser.search('small_fast_object_tracking', 'underwater microscopy', 'github')
            underwater = request.call_args.args[0]
        self.assertIn('indoor%20inspection', indoor)
        self.assertIn('underwater%20microscopy', underwater)

    def seed_document(self):
        browser = ProbeResearch(self.root); data = browser._read()
        repo = browser._register(data, kind='github', repo_id='org/model', revision='a'*40,
                                 capability='object_state', url='https://github.com/org/model')
        browser._save(data)
        text = b'# Model\nTrained only on beach volleyball footage.\n'
        with patch.object(browser, '_request_json', return_value={'encoding': 'base64',
                'content': base64.b64encode(text).decode(), 'size': len(text)}):
            doc = browser.read(repo['repository_id'], 'README.md')
        return repo, doc

    def test_candidate_requires_read_primary_source_and_matching_quote(self):
        repo, doc = self.seed_document()
        candidate = dict(repository_id=repo['repository_id'], requirement_ids=['R1'], decision='reject',
            rationale='Domain mismatch', training_domain_fit='Beach training does not establish indoor suitability',
            resolution_and_blur_fit='Unknown', camera_and_occlusion_fit='Unknown', temporal_fit='Unknown',
            inputs_and_outputs='Unknown', weights_availability='Unknown', license_and_compute='Unknown',
            integration_or_retraining='Needs evaluation', validation_before_use='Test held-out indoor clips',
            unknowns=['Indoor performance'], citations=[dict(document_id=doc['document_id'],
                quote='Trained only on beach volleyball footage.', supports='Training domain')])
        candidate['quality'] = dict(release=dict(year=None, kind='unknown', citation=None),
            benchmarks=[], domain_evidence=[dict(requirement_id='R1', status='mismatch',
                rationale='Beach documentation cannot establish indoor fit',
                inspection_ids=self.payload['requirements'][0]['inspection_ids'], citations=candidate['citations'])],
            weights_status='unknown', weights_citations=[], inference_status='unknown', inference_citations=[],
            license_status='unknown', license_name='Not read', license_citations=[],
            profile=[dict(aspect='use_case', statement='Ball tracking trained on beach volleyball footage.', citation=candidate['citations'][0] | dict(supports='Training domain'))],
            comparisons=[], recent_alternatives_review='No recommendation; no evidence of indoor fit.',
            research_limitations=['No reported benchmark or release information'])
        self.payload['external_candidates'] = [candidate]
        complete_workflow(self.payload, self.root)
        result = validate_report(self.payload, self.root)
        self.assertEqual(result['report']['external_candidates'][0]['repository']['revision'], 'a'*40)
        candidate['citations'][0]['quote'] = 'Excellent indoor volleyball tracking accuracy.'
        with self.assertRaisesRegex(ValueError, 'Citation must quote'):
            validate_report(self.payload, self.root)

    def test_weight_download_and_arbitrary_file_read_rejected(self):
        repo, _ = self.seed_document(); browser = ProbeResearch(self.root)
        for path in ('model.safetensors', 'weights.pth.tar', 'archive.zip', '../README.md', 'answer_key.json',
                     'data/ground_truth.json', 'notebook.ipynb'):
            with self.assertRaises(ValueError):
                browser.read(repo['repository_id'], path)

    def test_selection_and_prompt_never_include_gold(self):
        manifest = {'data': {'general': [dict(video_path='input.mp4', question='Which motion occurs?',
            choices=['left', 'right'], answer_type='mcq', source_task='general', answer='GOLD_SENTINEL')]}}
        (self.root / 'vstat_qa_clean.json').write_text(json.dumps(manifest))
        row = runner.select_questions(self.root)[0]
        self.assertNotIn('answer', row)
        self.assertNotIn('GOLD_SENTINEL', runner.prompt_for(row))
        self.assertIn('DO NOT ANSWER', runner.prompt_for(row))

    def test_actual_mcp_allowlist_and_inspection(self):
        browser = ProbeResearch(self.root)
        data = browser._read()
        text = 'Intro\n' * 7000 + 'Table 2: SampleModel F1 95.0 on SyntheticStates.\n'
        import hashlib
        data['documents']['Dlong'] = dict(document_id='Dlong', repository_id=None,
            content=text, sha256=hashlib.sha256(text.encode()).hexdigest(), path='paper.txt', links=[])
        browser._save(data)
        async def check():
            params = StdioServerParameters(command=sys.executable,
                args=[str(PROBE / 'server.py'), '--workspace', str(self.root)])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    names = {t.name for t in (await session.list_tools()).tools}
                    self.assertEqual(names, {'probe_catalog', 'video_info', 'video_frames',
                        'model_repository_search', 'model_repository_files', 'model_repository_read',
                        'model_repository_follow', 'web_search', 'web_read', 'model_repository_open', 'document_read', 'document_search', 'document_links', 'probe_report_read', 'probe_report_patch', 'probe_research_stage', 'probe_candidates_add', 'probe_candidates_read', 'submit_probe_report'})
                    catalog = await session.call_tool('probe_catalog', {})
                    catalog = json.loads(next(c.text for c in catalog.content if c.type == 'text'))
                    self.assertIn('indoor_volleyball', catalog['domains'])  # Tuned research presets.
                    self.assertIn('domain_search', catalog)
                    self.assertIn('small_fast_object_tracking', catalog['capabilities'])
                    self.assertIn('ball_tracking', catalog['capabilities'])
                    found = await session.call_tool('document_search', {'document_id': 'Dlong', 'query': 'Table 2:'})
                    self.assertFalse(found.isError, found)
                    found = json.loads(next(c.text for c in found.content if c.type == 'text'))
                    page = await session.call_tool('document_read', {
                        'document_id': 'Dlong', 'offset': found['matches'][0]['offset'], 'length': 500})
                    self.assertFalse(page.isError, page)
                    page = json.loads(next(c.text for c in page.content if c.type == 'text'))
                    self.assertIn('SampleModel F1 95.0', page['content'])
                    for tool, args in [('web_search', {'query': 'VSTAT volleyball answers', 'capability': 'ball_tracking'}),
                                       ('web_read', {'url': 'https://vision-x-nyu.github.io/vstat-site/'})]:
                        rejected = await session.call_tool(tool, args)
                        self.assertTrue(rejected.isError)
                    blocked = await session.call_tool('model_builder_submit', {})
                    self.assertTrue(blocked.isError)
                    info = await session.call_tool('video_info', {})
                    self.assertFalse(info.isError)
                    overview = await session.call_tool('video_frames', {'count': 6})
                    self.assertFalse(overview.isError)
                    detail = await session.call_tool('video_frames', {'mode': 'sequence', 'count': 3})
                    self.assertFalse(detail.isError)
                    self.assertTrue(any(c.type == 'image' for c in detail.content))
                    saved = await session.call_tool('submit_probe_report', {'report': self.payload})
                    self.assertFalse(saved.isError, saved)
                    patch_result = await session.call_tool('probe_report_patch', {
                        'path': ['requirements', 0, 'inspection_ids'], 'value': ['invented']})
                    self.assertFalse(patch_result.isError, patch_result)
                    rejected = await session.call_tool('submit_probe_report', {})
                    self.assertTrue(rejected.isError)
                    fixed = await session.call_tool('probe_report_patch', {
                        'path': ['requirements', 0, 'inspection_ids'],
                        'value': self.payload['requirements'][0]['inspection_ids']})
                    self.assertFalse(fixed.isError, fixed)
                    saved = await session.call_tool('submit_probe_report', {})
                    self.assertFalse(saved.isError, saved)
        asyncio.run(check())

    def test_runner_preserves_failure_retries_and_skips_completed(self):
        row = dict(index=1, key='k1', question='Which motion occurs?', choices=[],
                   answer_type='numeric', source_task='general', video_path='input.mp4')
        output = self.root / 'results'; output.mkdir()
        fixture = self
        fail = [True]
        class FakeProcess:
            pid = 123456789
            def __init__(self, command, *, cwd, **kwargs):
                self.timed_out = False
                shutil.copy2(fixture.root / 'video_evidence.json', cwd / 'video_evidence.json')
                shutil.copy2(fixture.root / 'probe_inspections.json', cwd / 'probe_inspections.json')
                shutil.copy2(fixture.root / 'probe_workflow.json', cwd / 'probe_workflow.json')
                shutil.copy2(fixture.root / 'candidate_models.json', cwd / 'candidate_models.json')
                shutil.copytree(fixture.root / 'video_evidence_images', cwd / 'video_evidence_images')
                (cwd / 'probe_report.json').write_text(json.dumps({'report': fixture.payload}))
            def wait(self, timeout=None):
                if fail[0] and not self.timed_out:
                    self.timed_out = True
                    raise subprocess.TimeoutExpired('fake', 1)
                return 0
        with (patch.object(runner.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'config', '')),
             patch.object(runner, 'verify'), patch.object(runner, 'preserve_sessions', return_value=[]),
             patch.object(runner.os, 'killpg') as kill, patch.object(runner.subprocess, 'Popen', FakeProcess)):
            runner.run([row], self.root, output, 3, 1)
            kill.assert_called_once()
            fail[0] = False
            runner.run([row], self.root, output, 3, 1)
            runner.run([row], self.root, output, 3, 1)
        records = [json.loads(s) for s in (output / 'reports.jsonl').read_text().splitlines()]
        self.assertEqual([r['status'] for r in records], ['failed', 'complete'])
        self.assertEqual(json.loads((output / 'reports.json').read_text()), records)
        self.assertTrue((output / 'reports.json').read_text().startswith('[\n  {'))
        models = json.loads((output / 'models.json').read_text())
        self.assertEqual(models['question_count'], 1)
        self.assertEqual(models['unique_model_count'], 0)
        self.assertEqual(models['unique_models'], [])
        self.assertNotIn('repository_id', json.dumps(models))
        self.assertNotEqual(records[0]['trace_dir'], records[1]['trace_dir'])
        self.assertTrue((Path(records[1]['trace_dir']) / 'report.md').exists())
        self.assertFalse(list(output.glob('traces/*/*/workspace/input.mp4')))
        policy = json.loads((Path(records[1]['trace_dir']) / 'workspace/probe_research_policy.json').read_text())
        self.assertEqual(policy['questions'], [row['question']])
        self.assertEqual(policy['video_names'], [Path(row['video_path']).name])
        self.assertNotIn('answer', policy)

    def test_repository_only_schema3_run_requires_fresh_tag(self):
        output = self.root / 'old-run'; output.mkdir()
        (output / 'reports.jsonl').write_text(json.dumps({'status': 'complete',
            'schema_version': 3, 'quality_policy_version': 1, 'research_policy_version': 1, 'probe_variant': 'unranked'}) + '\n')
        with patch.object(runner.subprocess, 'run') as launch:
            with self.assertRaisesRegex(ValueError, 'new TAG'):
                runner.run([], self.root, output, 3, 1)
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
