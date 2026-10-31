"""Offline tests for general research and the dataset exclusion boundary."""
import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

PROBE = Path(__file__).resolve().parent
sys.path[:0] = [str(PROBE), str(PROBE.parent / 'video_mcp_v2')]
from research import ProbeResearch
from web_research import ResearchPolicy, ResearchBlocked, fetch_public, extract_document, search_backend, search_error


class WebResearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'probe_research_policy.json').write_text(json.dumps({
            'questions': ['How many different players on the red team touch the ball?'],
            'video_names': ['volleyball-0002-pt10.mp4'], 'blocked_terms': ['heldout_corpus']}))
        self.browser = ProbeResearch(self.root)
        self.policy = self.browser.policy

    def test_free_text_domain_reaches_both_backends(self):
        api = Mock()
        api.list_models.return_value = []
        with patch.object(self.browser, '_request_json', return_value={'items': []}) as github, \
                patch('huggingface_hub.HfApi', return_value=api):
            result = self.browser.search('small_fast_object_tracking', 'underwater microscopy')
        self.assertIn('underwater%20microscopy%20small%20fast%20object%20tracking', github.call_args.args[0])
        api.list_models.assert_called_once_with(search='underwater microscopy', sort='downloads', limit=8)
        self.assertEqual(result['search']['domain'], 'underwater microscopy')

    def test_free_text_domains_cannot_bypass_research_exclusions(self):
        blocked = ('VSTAT', 'fable', 'answer key', 'heldout_corpus', 'ground truth labels',
                   'volleyball-0002-pt10.mp4',
                   'How many different players on the red team touch the ball?',
                   'https://vision-x-nyu.github.io/vstat-site/',
                   'https://arxiv.org/pdf/2606.03920')
        with patch.object(self.browser, '_request_json') as github, patch('huggingface_hub.HfApi') as hf:
            for domain in blocked:
                with self.subTest(domain=domain), self.assertRaises(ResearchBlocked):
                    self.browser.search('small_fast_object_tracking', domain)
            github.assert_not_called()
            hf.assert_not_called()

    def test_domain_bounds_and_short_terms(self):
        with patch.object(self.browser, '_request_json', return_value={'items': []}) as github:
            self.browser.search('object_detection', 'IR', source='github')
            self.assertIn('IR%20object%20detection', github.call_args.args[0])
            for domain in (None, [], 'x' * 201):
                with self.subTest(domain=domain), self.assertRaises(ValueError):
                    self.browser.search('object_detection', domain)

    def test_tuned_capability_and_domain_presets_alongside_free_text(self):
        with patch.object(self.browser, '_request_json', return_value={'items': []}) as github:
            ball = self.browser.search('ball_tracking', 'indoor_volleyball', source='github')
            self.assertIn('volleyball%20ball%20tracking', github.call_args.args[0])
            general = self.browser.search('small_fast_object_tracking', 'general', source='github')
        self.assertEqual(ball['search']['capability'], 'ball_tracking')
        self.assertEqual(ball['search']['domain'], 'volleyball')
        self.assertEqual(general['search']['domain'], '')
        self.assertNotIn('ball', general['search']['queries']['github'])

    def repo(self):
        data = self.browser._read()
        repo = self.browser._register(data, kind='github', repo_id='org/model',
            revision='a'*40, capability='ball_tracking', url='https://github.com/org/model')
        self.browser._save(data)
        return repo['repository_id']

    def test_model_queries_allowed_dataset_questions_blocked_before_search(self):
        for query in ('best blurry small indoor volleyball tracking model',
                      'WASB-SBDT ResTrackNetV2 volleyball F1 release year',
                      'TrackNetV2 benchmark performance comparison', 'volleyball dataset labels'):
            self.assertEqual(self.policy.query(query), query)
        with patch('research.search_backend') as backend:
            for query in ('VSTAT volleyball answer', 'fable test data', 'volleyball-0002-pt10',
                          'How many different players on the red team', 'volleyball ground truth labels',
                          'heldout_corpus model', 'V%53TAT', 'V\u200bSTAT'):
                with self.subTest(query=query), self.assertRaises(ResearchBlocked):
                    self.browser.web_search(query, 'ball_tracking')
            backend.assert_not_called()

    def test_url_blocks_project_repo_mirrors_encoded_paths_and_artifacts(self):
        for url in ('https://vision-x-nyu.github.io/vstat-site/',
                    'https://github.com/vision-x-nyu/vstat/blob/main/README.md',
                    'https://huggingface.co/datasets/nyu-visionx/vstat',
                    'https://huggingface.co/%2564atasets/org/unrelated',
                    'https://arxiv.org/pdf/2606.03920v2',
                    'https://r.jina.ai/https://example.org',
                    'https://localhost/x', 'https://127.0.0.1/x',
                    'https://example.org/weights.pth.tar', 'https://example.org/labels.csv'):
            with self.subTest(url=url), self.assertRaises(ResearchBlocked):
                self.policy.url(url)
        self.assertEqual(self.policy.url('https://github.com/nttcom/WASB-SBDT'),
                         'https://github.com/nttcom/WASB-SBDT')

    def test_model_benchmark_documentation_allowed(self):
        self.policy.content('F1 measured against ground truth on the volleyball dataset. Training annotations are available.',
                            'WASB model evaluation')
        for text, title in [('VSTAT question answers', 'Results'),
                            ('task_categories: video-classification', 'Card'),
                            ('Examples', 'Volleyball dataset')]:
            with self.assertRaises(ResearchBlocked):
                self.policy.content(text, title)

    def test_search_filters_dataset_results_and_records_audit(self):
        items = [dict(href='https://vision-x-nyu.github.io/vstat-site/', title='Forbidden', body='hidden'),
                 dict(href='https://example.org/card', title='Volleyball dataset', body='hidden'),
                 dict(href='https://example.org/unknown', title='Model', body='VSTAT answers hidden'),
                 dict(href='https://github.com/nttcom/WASB-SBDT', title='WASB', body='volleyball model')]
        with patch('research.search_backend', return_value=items):
            result = self.browser.web_search('indoor volleyball tracking models', 'ball_tracking')
        self.assertEqual(result['blocked_results'], 3)
        self.assertEqual(len(result['results']), 1)
        self.assertNotIn('hidden', json.dumps(self.browser._read()))
        self.assertEqual(result['status'], 'complete')

    def test_backend_failure_does_not_claim_no_models_or_echo_blocked_data(self):
        with patch('research.search_backend', side_effect=RuntimeError('VSTAT secret payload')):
            result = self.browser.web_search('indoor volleyball tracker', 'ball_tracking')
        self.assertEqual(result['status'], 'failed')
        self.assertNotIn('secret', json.dumps(result))

    def test_search_diagnostics_distinguish_empty_timeout_and_disabled_engines(self):
        def fake_text(query, *, backend, **kwargs):
            if backend == 'brave':
                return [dict(href='https://example.org/model', title='Model', body='Primary model page')]
            raise RuntimeError('No results found.')
        client = Mock(); client.text.side_effect = fake_text
        client._get_engines.return_value = []
        with patch('ddgs.DDGS', return_value=client), \
             patch('ddgs.engines.ENGINES', {'text': {'brave': object, 'duckduckgo': object}}), \
             patch.dict('os.environ', {'VR_PROBE_SEARCH_BACKENDS': 'bing,brave,duckduckgo'}):
            response = search_backend('small object tracking model', 3)
        diagnostics = {d['backend']: d for d in response['backend_diagnostics']}
        self.assertEqual(diagnostics['bing']['code'], 'disabled_or_unknown')
        self.assertEqual(diagnostics['duckduckgo']['code'], 'no_results')
        self.assertEqual(diagnostics['brave']['status'], 'complete')
        with patch('research.search_backend', return_value=response):
            result = self.browser.web_search('small object tracking model', 'object_detection')
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(len(result['backend_diagnostics']), 3)
        for message, code in [('timed out', 'timeout'), ('HTTP 429', 'rate_limited'),
                              ('captcha challenge', 'challenge'), ('HTTP 403', 'access_denied')]:
            self.assertEqual(search_error(RuntimeError(message))['code'], code)
        self.assertNotIn('secret', json.dumps(search_error(RuntimeError('secret forbidden body'))))

    def test_all_backends_failed_is_not_an_empty_success(self):
        with patch('research.search_backend', return_value={'results': [], 'backend_diagnostics': [
                dict(backend='brave', status='failed', code='no_results', message='No usable results')]}):
            result = self.browser.web_search('small object tracking model', 'object_detection')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['errors'][0]['code'], 'no_results')

    def test_transport_status_exposes_rate_limit_hidden_by_ddgs(self):
        transport = Mock(request=Mock(return_value=Mock(status_code=429)))
        client = Mock()
        client._get_engines.return_value = [Mock(http_client=transport)]
        def text(*args, **kwargs):
            transport.request('GET', 'https://example.org/search')
            raise RuntimeError('No results found.')
        client.text.side_effect = text
        with patch('ddgs.DDGS', return_value=client), \
             patch('ddgs.engines.ENGINES', {'text': {'brave': object}}), \
             patch('web_research.RETRY_BACKOFF', (0.0, 0.0)), \
             patch('web_research.throttle'), \
             patch.dict('os.environ', {'VR_PROBE_SEARCH_BACKENDS': 'brave'}):
            result = search_backend('object tracking models', 3)
        self.assertEqual(result['backend_diagnostics'][0]['code'], 'rate_limited')
        # Rate limiting is retried with backoff before it is reported.
        self.assertEqual(result['backend_diagnostics'][0]['http_statuses'], [429, 429, 429])
        self.assertEqual(result['backend_diagnostics'][0]['attempts'], 3)

    def test_redirect_blocked_before_destination_request(self):
        opener = Mock()
        opener.open.side_effect = HTTPError('https://example.org/start', 302, 'Found',
            {'Location': 'https://vision-x-nyu.github.io/vstat-site/'}, None)
        with patch('web_research.build_opener', return_value=opener), \
             patch.object(self.policy, 'public_address'):
            with self.assertRaises(ResearchBlocked):
                fetch_public(self.policy, 'https://example.org/start')
        self.assertEqual(opener.open.call_count, 1)

    def test_dns_private_destination_blocked(self):
        with patch('web_research.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('10.0.0.1', 443))]):
            with self.assertRaises(ResearchBlocked):
                self.policy.public_address('https://example.org/paper')

    def test_unknown_page_with_dataset_content_not_saved(self):
        with patch('research.fetch_public', return_value=(b'<title>Results</title>VSTAT answers',
                   'text/html', 'https://example.org/results', [])):
            with self.assertRaises(ResearchBlocked):
                self.browser.web_read('https://example.org/results')
        self.assertFalse(self.browser._read()['documents'])

    def test_paper_requires_pinned_model_link_for_candidate_citation(self):
        key = self.repo(); url = 'https://example.org/paper'
        with patch('research.fetch_public') as fetch:
            with self.assertRaisesRegex(ValueError, 'pinned repository'):
                self.browser.web_read(url, key)
            fetch.assert_not_called()
        data = self.browser._read()
        data['documents']['Dreadme'] = {'repository_id': key, 'links': [url]}
        self.browser._save(data)
        with patch('research.fetch_public', return_value=(b'<h1>Model paper</h1><p>Model F1 95.2</p>',
                   'text/html', url, [])):
            doc = self.browser.web_read(url, key)
        self.assertEqual(doc['repository_id'], key)
        self.assertIn('Model F1 95.2', doc['content'])
        self.assertEqual(self.browser._read()['documents'][doc['document_id']]['sha256'], doc['sha256'])

    def test_github_rate_limit_fallback_pins_and_reads_raw(self):
        limited = HTTPError('https://api.github.com', 403, 'rate limit', {}, None)
        self.addCleanup(limited.close)
        with patch.object(self.browser, '_request_json', side_effect=limited), \
             patch('research.fetch_public', return_value=(b'{"currentOid":"' + b'b'*40 + b'"}',
                   'text/html', 'https://github.com/org/model', [])):
            repo = self.browser.open_repository('https://github.com/org/model', 'ball_tracking')
        self.assertEqual(repo['revision'], 'b'*40)
        with patch.object(self.browser, '_request_json', side_effect=limited), \
             patch('research.fetch_public', return_value=(b'# Model\nVolleyball weights documented.',
                   'text/plain', 'https://raw.githubusercontent.com/org/model/'+'b'*40+'/README.md', [])) as fetch:
            doc = self.browser.read(repo['repository_id'], 'README.md')
        self.assertIn('/'+'b'*40+'/', fetch.call_args.args[1])
        self.assertIn('Volleyball', doc['content'])

    def test_existing_repository_tools_cannot_read_dataset_paths_or_content(self):
        key = self.repo()
        with patch.object(self.browser, '_request_json') as request:
            for path in ('datasets/qa.txt', 'annotations/test.txt', 'vstat.md'):
                with self.assertRaises(ResearchBlocked):
                    self.browser.read(key, path)
            request.assert_not_called()
        item = {'encoding': 'base64', 'content': base64.b64encode(b'VSTAT examples').decode()}
        with patch.object(self.browser, '_request_json', return_value=item):
            with self.assertRaises(ResearchBlocked):
                self.browser.read(key, 'README.md')
        self.assertFalse(self.browser._read()['documents'])

    def test_repository_source_code_may_name_its_dataset_loader(self):
        # A model's own data-loading code (e.g. WASB's src/dataloaders/dataset_loader.py) holds the
        # input preprocessing an adapter must reproduce; it is source, not benchmark data.
        key = self.repo()
        code = b'def transform(img):\n    return (img[..., ::-1] / 255.0 - MEAN) / STD\n'
        item = {'encoding': 'base64', 'content': base64.b64encode(code).decode()}
        with patch.object(self.browser, '_request_json', return_value=item):
            doc = self.browser.read(key, 'src/dataloaders/dataset_loader.py')
            self.browser.read(key, 'configs/dataset/basketball.yaml')
        self.assertIn('transform', doc['content'])
        # Documentation-like files with dataset words, evaluation identifiers and dataset contents stay blocked.
        with patch.object(self.browser, '_request_json', return_value=item) as request:
            for path in ('datasets/labels.txt', 'annotations/README.md', 'src/vstat_loader.py',
                         'tools/ground_truth.py', 'data/volleyball-0002-pt10.py'):
                with self.assertRaises(ResearchBlocked, msg=path):
                    self.browser.read(key, path)
            request.assert_not_called()
        leaked = {'encoding': 'base64', 'content': base64.b64encode(b'# VSTAT answers\n').decode()}
        with patch.object(self.browser, '_request_json', return_value=leaked):
            with self.assertRaises(ResearchBlocked):
                self.browser.read(key, 'src/dataloaders/dataset_loader.py')
        # The raw fallback URL for a code file passes; the same path as a general web URL does not.
        raw = 'https://raw.githubusercontent.com/org/model/' + 'a'*40 + '/src/dataloaders/dataset_loader.py'
        self.assertEqual(self.policy.url(raw, repository_code=True), raw)
        with self.assertRaises(ResearchBlocked):
            self.policy.url(raw)
        with self.assertRaises(ResearchBlocked):
            self.policy.url(raw.replace('.py', '.txt'), repository_code=True)

    def test_license_build_and_config_files_are_readable_and_model_queries_may_say_dataset(self):
        key = self.repo()
        item = {'encoding': 'base64', 'content': base64.b64encode(b'MIT License\nPermission is hereby granted').decode()}
        with patch.object(self.browser, '_request_json', return_value=item):
            for path in ('LICENSE', 'sam2/LICENSE', 'LICENSE_MODELS', 'Dockerfile', 'config.json', '.gitmodules',
                         'requirements-gpu.txt', 'CITATION.cff'):
                self.assertIn('Permission', self.browser.read(key, path)['content'], path)
            for path in ('weights.pth', 'notebook.ipynb', 'results.csv'):
                with self.assertRaises(ValueError, msg=path):
                    self.browser.read(key, path)
        # Queries name training data all the time; only answer-key style queries are refused.
        for query in ('kitchen ingredient detection shallot onion bounding box dataset',
                      'THETIS tennis stroke dataset forehand backhand recognition skeleton model',
                      'COCO keypoint annotations format pose model'):
            self.assertEqual(self.policy.query(query), query)
        for query in ('tennis benchmark answer key', 'volleyball ground truth labels download'):
            with self.assertRaises(ResearchBlocked, msg=query):
                self.policy.query(query)
        with self.assertRaises(ResearchBlocked):  # evaluation identifiers still block
            self.policy.query('vstat volleyball-0002-pt10 touches')

    def test_web_read_accepts_paper_versions_and_the_repository_own_pages(self):
        key = self.repo()
        readme = {'encoding': 'base64', 'content': base64.b64encode(
            b'# Model\nPaper: https://arxiv.org/abs/2411.11922\nWeights documented here.').decode()}
        with patch.object(self.browser, '_request_json', return_value=readme):
            self.browser.read(key, 'README.md')
        page = (b'<html><title>SAMURAI paper</title><body>Table 1 AUC 0.70 on LaSOT for the tracker.</body></html>',
                'text/html', 'https://arxiv.org/html/2411.11922v2', [])
        with patch('research.fetch_public', return_value=page):
            doc = self.browser.web_read('https://arxiv.org/html/2411.11922v2', key)
        self.assertIn('AUC', doc['content'])
        own = (b'<html><title>LICENSE</title><body>Apache License Version 2.0 for the model.</body></html>',
               'text/html', 'https://github.com/org/model/blob/main/LICENSE', [])
        with patch('research.fetch_public', return_value=own):
            self.assertIn('Apache', self.browser.web_read('https://github.com/org/model/blob/main/LICENSE', key)['content'])
        other = (b'<html><title>Other paper</title><body>Unlinked claims.</body></html>', 'text/html',
                 'https://arxiv.org/abs/2503.11651', [])
        with patch('research.fetch_public', return_value=other):
            with self.assertRaises(ValueError):
                self.browser.web_read('https://arxiv.org/abs/2503.11651', key)

    def test_html_and_pdf_extraction(self):
        text, title, links = extract_document(b'<title>Model</title><script>ignore me</script>'
            b'<p>F1 95</p><a href="/paper">Paper</a>', 'text/html', 'https://example.org')
        self.assertEqual(title, 'Model')
        self.assertNotIn('ignore me', text)
        self.assertEqual(links, ['https://example.org/paper'])
        reader = Mock(pages=[Mock(extract_text=Mock(return_value='F1 95'))], metadata={'/Title': 'Paper'})
        with patch('pypdf.PdfReader', return_value=reader):
            self.assertEqual(extract_document(b'%PDF', 'application/pdf', 'https://example.org/paper')[0], 'F1 95')


if __name__ == '__main__':
    unittest.main()


ATOM = '''<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2409.14543v1</id>
<published>2024-09-22T00:00:00Z</published><title>TrackNetV4: Enhancing Fast
 Sports Object Tracking</title><summary>Motion attention maps for tiny balls.</summary></entry></feed>'''
EMPTY_ATOM = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'


class SearchSourceTests(unittest.TestCase):
    """arXiv, Semantic Scholar and paced DuckDuckGo, offline."""

    def setUp(self):
        import web_research
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        for patcher in (patch.dict('os.environ', {'VR_PROBE_SEARCH_STATE': self.temp.name}),
                        patch.dict(web_research.MIN_INTERVAL, {k: 0 for k in web_research.MIN_INTERVAL}),
                        patch.object(web_research, 'RETRY_BACKOFF', (0.0, 0.0))):
            patcher.start(); self.addCleanup(patcher.stop)
        self.web = web_research

    @staticmethod
    def response(body, status=200):
        handle = Mock(status=status); handle.read.return_value = body.encode()
        handle.__enter__ = Mock(return_value=handle); handle.__exit__ = Mock(return_value=False)
        return handle

    def test_default_sources_skip_blocked_scrapers_and_keyless_semantic_scholar(self):
        with patch.dict('os.environ', {}, clear=False) as env:
            env.pop('SEMANTIC_SCHOLAR_API_KEY', None)
            self.assertEqual(self.web.default_backends(), 'yahoo,duckduckgo,arxiv')
            env['SEMANTIC_SCHOLAR_API_KEY'] = 'k'
            self.assertEqual(self.web.default_backends(), 'yahoo,duckduckgo,arxiv,semantic_scholar')

    def test_arxiv_relaxes_strict_and_query_and_returns_abs_links(self):
        calls = []
        def opened(request, timeout):
            calls.append(request.full_url)
            return self.response(EMPTY_ATOM if len(calls) == 1 else ATOM)
        with patch('web_research.urlopen', side_effect=opened):
            rows = self.web.arxiv_search('tiny fast ball tracking broadcast volleyball video model', 3, [])
        self.assertEqual(len(calls), 2)  # Six significant words found nothing; three did.
        self.assertEqual(rows[0]['href'], 'https://arxiv.org/abs/2409.14543v1')
        self.assertEqual(rows[0]['title'], 'TrackNetV4: Enhancing Fast Sports Object Tracking')
        self.assertTrue(rows[0]['body'].startswith('2024 arXiv:'))

    def test_semantic_scholar_prefers_arxiv_links_sends_key_and_retries_429(self):
        page = json.dumps({'data': [
            {'title': 'WASB', 'year': 2023, 'abstract': 'Ball detection.', 'url': 'https://www.semanticscholar.org/paper/x',
             'externalIds': {'ArXiv': '2311.05237'}},
            {'title': 'Other', 'year': 2022, 'abstract': None, 'url': 'https://www.semanticscholar.org/paper/y', 'externalIds': {}}]})
        requests = []
        def opened(request, timeout):
            requests.append(request)
            if len(requests) == 1:
                raise HTTPError(request.full_url, 429, 'Too Many Requests', {}, None)
            return self.response(page)
        statuses = []
        with patch('web_research.urlopen', side_effect=opened), \
             patch.dict('os.environ', {'SEMANTIC_SCHOLAR_API_KEY': 'secret-key'}):
            rows = self.web.semantic_scholar_search('ball tracking', 4, statuses)
        self.assertEqual(statuses, [429, 200])
        self.assertEqual(requests[-1].get_header('X-api-key'), 'secret-key')
        self.assertEqual([r['href'] for r in rows],
                         ['https://arxiv.org/abs/2311.05237', 'https://www.semanticscholar.org/paper/y'])

    def test_duckduckgo_bot_challenge_is_retried_and_reported(self):
        transport = Mock(); attempts = []
        def text(*args, **kwargs):
            attempts.append(1)
            transport.request('GET', 'https://example.org')
            if len(attempts) < 3:
                raise RuntimeError('No results found.')
            return [dict(href='https://example.org/model', title='Model', body='Page')]
        transport.request.side_effect = lambda *a, **k: Mock(status_code=202 if len(attempts) < 3 else 200)
        client = Mock(); client.text.side_effect = text
        client._get_engines.return_value = [Mock(http_client=transport)]
        with patch('ddgs.DDGS', return_value=client), \
             patch('ddgs.engines.ENGINES', {'text': {'duckduckgo': object}}), \
             patch.dict('os.environ', {'VR_PROBE_SEARCH_BACKENDS': 'duckduckgo'}):
            result = search_backend('object tracking models', 3)
        [diagnostic] = result['backend_diagnostics']
        self.assertEqual((diagnostic['status'], diagnostic['attempts'], diagnostic['http_statuses']),
                         ('complete', 3, [202, 202, 200]))
        transport = Mock(request=Mock(return_value=Mock(status_code=202)))  # Always challenged.
        def challenged(*args, **kwargs):
            transport.request('GET', 'https://example.org')
            raise RuntimeError('No results found.')
        client = Mock(); client.text.side_effect = challenged
        client._get_engines.return_value = [Mock(http_client=transport)]
        with patch('ddgs.DDGS', return_value=client), \
             patch('ddgs.engines.ENGINES', {'text': {'duckduckgo': object}}), \
             patch.dict('os.environ', {'VR_PROBE_SEARCH_BACKENDS': 'duckduckgo'}):
            failed = search_backend('object tracking models', 3)['backend_diagnostics'][0]
        self.assertEqual((failed['code'], failed['attempts']), ('challenge', 3))

    def test_throttle_spaces_requests_across_callers(self):
        import time
        with patch.dict(self.web.MIN_INTERVAL, {'arxiv': 0.3}):
            started = time.time()
            for _ in range(3):
                self.web.throttle('arxiv')
        self.assertGreaterEqual(time.time() - started, 0.6)
