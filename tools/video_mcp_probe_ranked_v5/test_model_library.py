"""Offline research cache coverage: discovery gate, provenance, publication and reuse."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import test_ranked_probe as fixture
from model_library import Library, ProbeLibrary, publish_research, publication_audit, digest, import_documents
from research import ProbeResearch
from research_workflow import ResearchWorkflow
from candidate_queue import CandidateQueue
from sam3_jobs import write_json


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.RankedProbeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.root = self.fixture.root
        self.research = ProbeResearch(self.root)
        data = self.research._read()
        import hashlib
        for key,doc in data['documents'].items():
            doc.update(document_id=key,sha256=hashlib.sha256(doc['content'].encode()).hexdigest(),path='README.md',links=[])
        self.research._save(data)
        self.library = Library(self.root/'cache')
        self.env = {'VR_RESEARCH_CACHE':str(self.library.root)}
        self.report = fixture.validate_report(self.fixture.payload,self.root)
        self.ids = publish_research(self.root,self.report,env=self.env)
        self.access = ProbeLibrary(self.root,self.research,self.library)

    def test_only_after_independent_discovery_with_frozen_candidates(self):
        workflow = self.root/'probe_workflow.json'
        state = json.loads(workflow.read_text())
        write_json(workflow,dict(state,stage='discover'))
        with self.assertRaisesRegex(ValueError,'independent discovery'):
            self.access.lookup('org/first')
        write_json(workflow,state)
        data=self.research._read(); original=deepcopy(data)
        data['history']=[h for h in data['history'] if h['action']!='web_search'];self.research._save(data)
        with self.assertRaises(ValueError):self.access.lookup('org/first')
        self.research._save(original)
        result=self.access.lookup('org/first')
        self.assertEqual(len(result['entries']),1)
        with self.assertRaisesRegex(ValueError,'saved in the independent'):
            self.access.lookup('all models')
        CandidateQueue(self.root).add([dict(name='org/new',requirement_ids=['R1'],reason='Added after seeing cache')])
        ResearchWorkflow(self.root).advance('verify')
        with self.assertRaisesRegex(ValueError,'independent discovery snapshot'):
            self.access.lookup('org/new')
        draft=CandidateQueue(self.root).draft();draft['requirements'][0]['fact_or_event_needed']='changed need'
        write_json(self.root/'probe_report_draft.json',draft)
        # Refining adequacy after reading documentation is legitimate. The independent
        # candidate snapshot stays frozen, while current evidence can improve.
        self.assertTrue(self.access.lookup('org/first')['entries'])

    def test_optional_candidate_still_requires_independent_web_search(self):
        draft=CandidateQueue(self.root).draft()
        for requirement in draft['requirements']:requirement['adequacy']='sufficient'
        draft['search_briefs']=[];write_json(self.root/'probe_report_draft.json',draft)
        data=self.research._read();data['history']=[h for h in data['history'] if h['action']!='web_search']
        self.research._save(data)
        with self.assertRaisesRegex(ValueError,'independent web discovery'):
            self.access.lookup('org/first')

    def test_read_requires_lookup_and_restores_citable_documents(self):
        with self.assertRaisesRegex(ValueError,'Look up'):
            self.access.read('org/first',self.ids[0])
        result=self.access.lookup('org/first');key=result['entries'][0]['entry_id']
        data=self.research._read();data['documents']={};self.research._save(data)
        entry=self.access.read('org/first',key)
        doc=self.research.document_read(entry['documents'][0]['document_id'])
        self.assertIn('SyntheticModel F1 95.0',doc['content'])
        self.assertEqual(entry['facts']['benchmarks'][0]['value'],95.0)
        # The video-independent profile is cached and its use case is listed at lookup.
        self.assertEqual(entry['facts']['profile'][0]['aspect'],'use_case')
        listed=[e for e in result['entries'] if e['kind']=='research']
        self.assertEqual(len(listed),1)
        self.assertEqual(listed[0]['profile'],[dict(aspect=i['aspect'],statement=i['statement'])
                                               for i in entry['facts']['profile']])
        # A newly reconstructed report still passes the ordinary citation/quality gate.
        other=self.access.lookup('org/fallback')
        self.access.read('org/fallback',other['entries'][0]['entry_id'])
        fixture.validate_report(self.fixture.payload,self.root)

    def test_no_question_judgments_and_parallel_publication_is_immutable(self):
        report=deepcopy(self.report)
        report['question']='PRIVATE QUESTION';report['report']['requirements'][0]['adequacy_reason']='PRIVATE FIT'
        for c in report['report']['external_candidates']:c['rationale']='PRIVATE RANKING'
        def publish(_):return publish_research(self.root,report,env=self.env)
        with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(publish,range(6)))
        self.assertTrue(all(v==self.ids for v in results))
        self.assertEqual(len(list((self.library.root/'entries').glob('*.json'))),2)
        index=json.loads((self.library.root/'index.json').read_text())
        self.assertEqual({e['model'] for e in index['entries'].values()},{'org/first','org/fallback'})
        text=''.join(p.read_text() for p in (self.library.root/'entries').glob('*.json'))
        self.assertNotIn('PRIVATE',text)
        self.assertNotIn('inspection_ids',text)
        self.assertNotIn('requirement_ids',text)
        value=self.library.read(self.ids[0]);old=value['published_at']
        publish(0);self.assertEqual(self.library.read(self.ids[0])['published_at'],old)

    def test_parallel_lookups_preserve_authorizations_and_opt_in_tools(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(self.access.lookup,['org/first','org/fallback','org/first']))
        self.assertEqual(len(json.loads((self.root/'model_library_access.json').read_text())['lookups']),3)
        import asyncio
        import importlib.util
        spec=importlib.util.spec_from_file_location('cache_ranked_server',Path(__file__).with_name('server.py'))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch.dict(os.environ,self.env):
            server=module.create_server(self.root)
            names={tool.name for tool in asyncio.run(server.list_tools())}
            self.assertTrue({'model_library_lookup','model_library_read'} <= names)
            self.assertFalse({'model_library_search','model_library_list'} & names)
        with patch.dict(os.environ,{},clear=True):
            names={tool.name for tool in asyncio.run(module.create_server(self.root).list_tools())}
            self.assertNotIn('model_library_lookup',names)

    def test_reassessing_a_model_merges_into_its_single_entry(self):
        def research_entries():
            return sorted(v['payload']['repository']['repo_id'] for v in
                          (self.library.read(k) for k in json.loads((self.library.root/'index.json').read_text())['entries'])
                          if v['payload']['kind']=='research')
        before=research_entries()
        self.assertEqual(len(before),len(set(before)))
        # A later assessment that read one more document and wrote a new profile.
        data=self.research._read();rid=next(iter(data['repositories']))
        import hashlib
        extra='Runs at 40 fps on one GPU.'
        data['documents']['Dextra']=dict(document_id='Dextra',repository_id=rid,path='SPEED.md',content=extra,
            sha256=hashlib.sha256(extra.encode()).hexdigest(),links=[],url='https://github.com/x/SPEED.md')
        self.research._save(data)
        report=deepcopy(self.report)
        candidate=next(c for c in report['report']['external_candidates'] if c['repository_id']==rid)
        new_profile=[dict(aspect='use_case',statement='A newer description of the same model.',
                          citation=candidate['quality']['profile'][0]['citation'])]
        candidate['quality']['profile']=new_profile
        publish_research(self.root,report,env=self.env)
        self.assertEqual(research_entries(),before)
        merged=next(self.library.read(k) for k in json.loads((self.library.root/'index.json').read_text())['entries']
                    if self.library.read(k)['payload']['kind']=='research'
                    and self.library.read(k)['payload']['repository']['repository_id']==rid)
        self.assertIn('Dextra',merged['payload']['documents'])
        self.assertEqual(merged['payload']['facts']['profile'],new_profile)
        self.assertEqual(len(list((self.library.root/'entries').glob('*.json'))),
                         len(json.loads((self.library.root/'index.json').read_text())['entries']))

    def test_corruption_expiry_revision_and_policy_do_not_reuse(self):
        key=self.ids[0];path=self.library.root/'entries'/f'{key}.json'
        original=json.loads(path.read_text())
        value=deepcopy(original);value['payload']['facts']['weights_status']='invented';write_json(path,value)
        with self.assertRaisesRegex(ValueError,'integrity'):self.library.read(key)
        value=deepcopy(original);value['published_at']=(datetime.now(timezone.utc)-timedelta(days=40)).isoformat();write_json(path,value)
        with self.assertRaisesRegex(ValueError,'stale'):self.library.read(key)
        self.assertEqual(self.library.matching(['org/first']),[])
        write_json(path,original)
        repo=dict(original['payload']['repository'],revision='b'*40)
        self.assertEqual(self.library.matching(repository=repo),[])
        with patch('model_library.policies',return_value={'new':True}):
            with self.assertRaisesRegex(ValueError,'policy'):self.library.read(key)

    def test_cache_import_keeps_fresh_metadata_and_checks_document_hash(self):
        value=self.library.read(self.ids[0]);payload=deepcopy(value['payload'])
        data=self.research._read();rid=payload['repository']['repository_id']
        data['repositories'][rid]['metadata']={'new':'fresh'};self.research._save(data)
        import_documents(payload,self.research)
        self.assertEqual(self.research._read()['repositories'][rid]['metadata'],{'new':'fresh'})
        next(iter(payload['documents'].values()))['content']='changed'
        with self.assertRaisesRegex(ValueError,'hash mismatch'):import_documents(payload,self.research)

    def test_ratings_aggregate_by_coarse_domain_without_video_details(self):
        from model_library import coarse_domain, training_evidence
        # v5 (footage.py): text without a footage type keeps only its pre-v5 preset word, never other details.
        self.assertEqual(coarse_domain('Indoor professional volleyball broadcast, Japan vs Germany, VNL'), 'unknown:volleyball')
        self.assertEqual(coarse_domain('beach volleyball, sunny'), 'unknown:beach volleyball')
        self.assertEqual(coarse_domain('table tennis rally'), 'unknown:table tennis')
        self.assertEqual(coarse_domain('underwater microscopy'), 'unknown:')
        self.assertEqual(coarse_domain('first_person: Wall painting, Lisbon 2024'), 'first_person:wall painting lisbon')
        saved = self.library.read(self.ids[0])['payload']
        def rate(verdict, label, observation):
            payload = dict(kind='rating', names=[saved['repository']['repo_id']], repository=saved['repository'],
                           repositories={}, documents={}, checkpoint='ckpt', capability='ball_tracking',
                           verdict=verdict, footage=dict(domain=label, width=640, height=360, fps=25.0),
                           observation=observation)
            self.library.publish(payload, dict(stage='inference_rating'))
        rate('useful', 'indoor_volleyball', 'a'); rate('useful', 'indoor_volleyball', 'b')
        rate('uncertain', 'tennis', 'c')
        write_json(self.library.root/'recommendations.json', dict(recommendations=[dict(domain='indoor_volleyball')]))
        evidence = training_evidence(self.env)
        rows = {r['domain']: r for r in evidence['ratings']}
        self.assertEqual(rows['unknown:volleyball']['ratings'], dict(useful=2, uncertain=0, unusable=0))
        self.assertEqual(rows['unknown:tennis']['ratings']['uncertain'], 1)
        self.assertEqual(evidence['recommendations'], [dict(domain='indoor_volleyball')])
        self.assertNotIn('observation', json.dumps(evidence))  # Run identities are not exposed.

    def test_reruns_of_one_question_count_once_latest_wins(self):
        from model_library import training_evidence
        saved = self.library.read(self.ids[0])['payload']
        def rate(verdict, observation, question, at):
            payload = dict(kind='rating', names=[saved['repository']['repo_id']], repository=saved['repository'],
                           repositories={}, documents={}, checkpoint='ckpt', capability='ball_tracking',
                           verdict=verdict, footage=dict(domain='indoor volleyball', width=640, height=360, fps=25.0),
                           observation=observation, question=question, evidence_at=at)
            self.library.publish(payload, dict(stage='inference_rating'))
        now = datetime.now(timezone.utc)
        rate('useful', 'run1', 'q1', (now-timedelta(days=2)).isoformat())
        rate('useful', 'run2', 'q1', (now-timedelta(days=1)).isoformat())
        rate('uncertain', 'run3', 'q1', now.isoformat())   # Latest rerun of q1 replaces the two above.
        rate('useful', 'run3', 'q2', now.isoformat())
        rows = {r['domain']: r for r in training_evidence(self.env)['ratings']}
        self.assertEqual(rows['unknown:volleyball']['ratings'], dict(useful=1, uncertain=1, unusable=0))
        self.assertNotIn('q1', json.dumps(training_evidence(self.env)))

    def test_research_evidence_carries_no_grading_or_question_link(self):
        """Only domain-level priors reach research: nothing graded, nothing tied to a question."""
        import model_library
        from model_library import training_evidence
        for name in ('publish_outcomes', 'same_question_evidence', 'required_same_question', 'workspace_question'):
            self.assertFalse(hasattr(model_library, name), name)
        text = json.dumps(training_evidence(self.env))
        for field in ('same_question', 'correct', 'graded', 'required_models', '"question"'):
            self.assertNotIn(field, text)

    def test_integration_entry_with_its_own_note_is_readable(self):
        from model_library import public_entry
        saved = self.library.read(self.ids[0])
        payload = dict(saved['payload'], kind='integration', note='Previously executed; recheck fit.')
        payload.pop('policy_versions')
        key = self.library.publish(payload, dict(stage='inference'))
        entry = public_entry(self.library.read(key))
        self.assertEqual((entry['kind'], entry['note']), ('integration', 'Previously executed; recheck fit.'))

    def test_unfinished_integration_publishes_latest_attempt_and_error(self):
        import hashlib
        from model_library import publish_attempts, public_entry
        rid = next(k for k, v in json.loads((self.root/'model_repositories.json').read_text())['repositories'].items()
                   if v['repo_id'] == 'org/first')
        jobs = self.root/'jobs'
        for request_id, stage, error in (('a'*64, 'build', 'resolver conflict'), ('b'*64, 'smoke', "No module named 'dill'")):
            (jobs/request_id).mkdir(parents=True)
            code = f'print("{stage}")'
            write_json(jobs/request_id/'plan.json', dict(adapter_code=code, adapter_sha256=hashlib.sha256(code.encode()).hexdigest(),
                packages=['torch==2.4.1'], environment={}, editable_repositories=[], requirement_files=[],
                requires_cuda=True, cached_artifacts=[], repositories=[dict(repository_id=rid)]))
            write_json(jobs/request_id/'job.json', dict(status='failed', stage=stage, error=error))
        write_json(self.root/'model_builder_requests.json', dict(requests=[
            dict(request_id=r, parameters=dict(repositories=[dict(repository_id=rid)])) for r in ('a'*64, 'b'*64)]))
        report = dict(models=[dict(repository_id=rid, status='blocked', checkpoint='ckpt', reason='Add dill to packages.'),
                              dict(repository_id=rid, status='inferred', checkpoint='ckpt')])
        ids = publish_attempts(self.root, report, jobs, env=self.env)
        self.assertEqual(len(ids), 1)
        entry = public_entry(self.library.read(ids[0]))
        self.assertEqual((entry['kind'], entry['attempts'], entry['execution_verified']), ('integration_attempt', 2, False))
        self.assertEqual(entry['last_failure'], dict(stage='smoke', error="No module named 'dill'"))  # Latest attempt.
        self.assertEqual(entry['recipe']['adapter_code'], 'print("smoke")')
        self.assertIn('NOT a working recipe', entry['note'])

    def test_capability_check_lists_cached_models_after_web_discovery(self):
        workflow = self.root/'probe_workflow.json'
        state = json.loads(workflow.read_text())
        write_json(workflow, dict(state, stage='discover'))
        with self.assertRaisesRegex(ValueError, 'independent discovery'):
            self.access.capability_check('object_state')
        write_json(workflow, state)
        with self.assertRaisesRegex(ValueError, 'listed by one of the saved tasks'):
            self.access.capability_check('pose')
        saved = self.library.read(self.ids[0])['payload']
        # A model known only from the cache (rated in training, never in this discovery list).
        cached_only = dict(saved['repository'], repo_id='org/cached-only', url='https://github.com/org/cached-only')
        for domain, verdict, question in (('indoor volleyball', 'useful', 'q1'), ('tennis', 'unusable', 'q2')):
            self.library.publish(dict(kind='rating', names=['org/cached-only'], repository=cached_only, repositories={},
                documents={}, checkpoint='ckpt', capability='object_state', verdict=verdict, question=question,
                footage=dict(domain=domain, width=640, height=360, fps=25.0), observation=question), dict(stage='inference_rating'))
        result = self.access.capability_check('object_state', 'indoor volleyball broadcast')
        first = result['models'][0]
        self.assertEqual(first['model'], 'org/cached-only')   # Useful on the matching domain ranks first.
        self.assertEqual(first['matching_domain_ratings'], dict(same_activity=dict(useful=1)))
        self.assertEqual(first['ratings']['unknown:tennis'], dict(unusable=1))
        self.assertIn(saved['repository']['repo_id'], [m['model'] for m in result['models']])
        checks = json.loads((self.root/'model_library_access.json').read_text())['capability_checks']
        self.assertEqual([c['capability'] for c in checks], ['object_state'])
        # A model returned by the check can then be looked up although discovery never named it.
        self.assertTrue(self.access.lookup('org/cached-only')['entries'])

    def test_report_needs_a_cache_check_for_every_task_capability(self):
        from report import validate_cache_checks, Requirement
        payload = deepcopy(self.fixture.payload)
        with patch.dict(os.environ, self.env):
            with self.assertRaisesRegex(ValueError, 'cache_check'):
                fixture.validate_report(payload, self.root)
            for plan in payload['requirement_plans']:
                plan['cache_check'] = 'Cache listed the verified candidates; no further cached model for this task.'
            with self.assertRaisesRegex(ValueError, 'model_library_capability.*object_state'):
                fixture.validate_report(payload, self.root)
            self.access.capability_check('object_state', 'synthetic')
            fixture.validate_report(payload, self.root)
            # Tasks the current tools cover still need their capabilities checked.
            requirement = Requirement.model_validate(dict(payload['requirements'][0], adequacy='sufficient',
                                                          capabilities=['object_state', 'pose'], combination='pose per state'))
            with self.assertRaisesRegex(ValueError, 'pose'):
                validate_cache_checks([requirement], self.root)

    def test_tasks_with_several_capabilities_explain_the_combination(self):
        payload = deepcopy(self.fixture.payload)
        payload['requirements'][0]['capabilities'] = ['object_state', 'pose']
        with self.assertRaisesRegex(ValueError, 'combination'):
            fixture.validate_report(payload, self.root)
        legacy = dict(payload['requirements'][0], capability='pose'); legacy.pop('capabilities'); legacy.pop('combination')
        from report import Requirement
        self.assertEqual(Requirement.model_validate(legacy).capabilities, ['pose'])

    def test_publication_errors_do_not_discard_validated_work(self):
        with patch.dict(os.environ,self.env):
            result=publication_audit(self.root,'probe',lambda *a:(_ for _ in ()).throw(OSError('read-only cache')))
        self.assertEqual(result['status'],'failed')
        self.assertTrue((self.root/'research_cache_probe.json').exists())


if __name__=='__main__':unittest.main()
