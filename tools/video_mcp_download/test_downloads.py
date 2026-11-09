"""No paid calls, model downloads or GPU jobs. Transport/HF metadata are mocked."""
import asyncio
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from urllib.error import HTTPError
from email.message import Message

from acquisition import Artifact, Downloads
from storage import ModelStore, CapacityError, atomic_json, config, digest
from transport import ArtifactPolicy, Transport, drive_id
from server import create_server


@contextmanager
def body(raw=b'weights', declared=None, metadata=None):
    yield io.BytesIO(raw), declared, metadata or {'host': 'example.org'}


def competing_writer(settings, value, output):
    try:
        ModelStore(settings).acquire({'url': 'https://example.org/' + value}, value + '.pth',
                                    lambda: body(b'x'*25_000))
        output.put('complete')
    except CapacityError:
        output.put('capacity')


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = dict(directory=str(self.root/'models'), max_bytes=80_000)
        self.store = ModelStore(self.settings)

    def test_yaml_relative_path_and_decimal_capacity(self):
        path = self.root/'settings.yaml'
        path.write_text('storage:\n  directory: weights\n  max_gb: 500\n')
        value = config(path)
        self.assertEqual(value['max_bytes'], 500_000_000_000)
        self.assertEqual(value['directory'], str(self.root/'weights'))
        for bad in ('0', '-1', '.nan', 'true'):
            path.write_text(f'storage:\n  directory: weights\n  max_gb: {bad}\n')
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config(path)

    def test_reuse_checks_hash_and_never_fetches_again(self):
        first = self.store.acquire({'url': 'https://example.org/model.pth'}, 'model.pth', lambda: body())
        second = self.store.acquire(first['source'], 'model.pth', Mock(side_effect=AssertionError('network')))
        self.assertTrue(second['reused'])
        self.assertEqual(first['sha256'], second['sha256'])
        Path(first['local_path']).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'verification'):
            self.store.acquire(first['source'], 'model.pth', lambda: body())

    def test_declared_and_unknown_lengths_cannot_exceed_remaining_capacity(self):
        for declared in (100_000, None):
            with self.subTest(declared=declared), self.assertRaises(CapacityError):
                self.store.acquire({'url': 'https://example.org/large.pth'}, 'large.pth',
                                   lambda: body(b'x'*100_000, declared))
            self.assertFalse(list(self.store.root.rglob('.partial')))
            self.assertLessEqual(self.store.used(), self.store.maximum)

    def test_existing_files_and_interrupted_partials_count(self):
        self.store.root.mkdir()
        (self.store.root/'existing.pth').write_bytes(b'x'*55_000)
        (self.store.root/'.interrupted').write_bytes(b'x'*10_000)
        self.assertEqual(self.store.status()['used_bytes'], 65_000)
        with self.assertRaises(CapacityError):
            self.store.acquire({'url': 'https://example.org/new.pth'}, 'new.pth', lambda: body())
        self.assertEqual((self.store.root/'existing.pth').stat().st_size,55_000)

    def test_truncated_hash_mismatch_and_html_clean_up(self):
        for raw, declared, sha in [(b'x', 3, None), (b'x', None, '0'*64), (b'<html>login', None, None)]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.store.acquire({'url': 'https://example.org/a.pth'}, 'a.pth',
                                   lambda: body(raw,declared), expected_sha256=sha)
            self.assertFalse(list(self.store.root.rglob('a.pth')))
            self.assertFalse(list(self.store.root.rglob('.partial')))

    def test_symlinks_are_rejected(self):
        self.store.root.mkdir()
        (self.store.root/'escape').symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.store.status()

    def test_parallel_processes_share_one_capacity(self):
        # Two 25 KB payloads cannot both fit with their manifests in a 50 KB store.
        settings = dict(self.settings, max_bytes=50_000)
        ctx = multiprocessing.get_context('fork'); queue = ctx.Queue()
        processes = [ctx.Process(target=competing_writer,args=(settings,str(i),queue)) for i in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(10); self.assertEqual(process.exitcode,0)
        self.assertEqual(sorted([queue.get(timeout=2),queue.get(timeout=2)]), ['capacity','complete'])
        self.assertLessEqual(ModelStore(settings).used(),50_000)


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name)
        self.repo = dict(repository_id='Qtest',kind='github',repo_id='org/model',revision='a'*40,
                         capability='ball_tracking',url='https://github.com/org/model',metadata={})
        self.url = 'https://drive.google.com/file/d/1234567890abcdef/view'
        self.content = 'Use the indoor checkpoint model.pth. Download: ' + self.url + ' Code and weights: MIT License.'
        self.doc = dict(document_id='Dtest', repository_id='Qtest', path='MODEL_ZOO.md',
                        url='https://github.com/org/model/blob/'+'a'*40+'/MODEL_ZOO.md',
                        content=self.content,links=[self.url],sha256=hashlib.sha256(self.content.encode()).hexdigest())
        atomic_json(self.workspace/'download_selection.json',dict(candidates=[dict(repository_id='Qtest',repository=self.repo)]))
        atomic_json(self.workspace/'model_repositories.json',dict(repositories={'Qtest':self.repo},documents={'Dtest':self.doc},history=[]))
        self.settings = dict(directory=str(self.workspace/'store'),max_bytes=100_000,network_timeout=3)
        self.service = Downloads(self.workspace,self.settings)
        self.artifact = dict(filename='model.pth',role='weights',document_id='Dtest',
            quote='Use the indoor checkpoint model.pth.',purpose='Indoor ball tracking',url=self.url)
        self.licenses = [dict(name='MIT', covers='code and model.pth', document_id='Dtest',
                              quote='Code and weights: MIT License.')]

    def test_plan_requires_a_cited_license(self):
        for licenses in ([], [dict(self.licenses[0], quote='Code and weights: Apache License.')],
                         [dict(self.licenses[0], document_id='Dmissing')]):
            with self.subTest(licenses=licenses), self.assertRaises(ValueError):
                self.service.plan('Qtest','checkpoint','fit',[self.artifact],licenses)
        plan = self.service.plan('Qtest','checkpoint','fit',[self.artifact],self.licenses)
        saved = json.loads((self.workspace/'download_plans.json').read_text())['Qtest']
        self.assertEqual(saved['plan_id'], plan['plan_id'])
        self.assertEqual(saved['licenses'][0]['name'], 'MIT')

    def test_documented_plan_download_report_round_trip(self):
        plan = self.service.plan('Qtest','indoor checkpoint','Matches the documented conditions',[self.artifact],self.licenses)
        with patch.object(self.service.transport,'open',side_effect=lambda url:body(b'actual weights',14)):
            self.service.start(plan['plan_id'])
            result = self.service.status(plan['plan_id'],20)
        self.assertEqual(result['status'],'complete')
        report = self.service.submit()
        self.assertEqual(report['models'][0]['model'],'org/model')
        self.assertFalse(report['inference_executed'])
        self.assertEqual(report['models'][0]['files'][0]['sha256'],hashlib.sha256(b'actual weights').hexdigest())

    def test_unselected_model_undocumented_url_false_quote_and_escape_are_rejected(self):
        for field,value in [('url','https://example.org/unseen.pth'),('quote','Fabricated documentation excerpt'),
                            ('filename','../../outside.pth'),('filename','manifest.json')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.service.plan('Qtest','checkpoint','fit',[dict(self.artifact,**{field:value})],self.licenses)
        with self.assertRaises(ValueError):
            self.service.plan('Qunknown','checkpoint','fit',[self.artifact],self.licenses)

    def set_content(self, content, links=()):
        self.doc.update(content=content, links=list(links), sha256=hashlib.sha256(content.encode()).hexdigest())
        atomic_json(self.workspace/'model_repositories.json',dict(repositories={'Qtest':self.repo},documents={'Dtest':self.doc},history=[]))

    def test_plain_http_url_quoted_in_document_is_fetched_over_http_only_for_that_host(self):
        http = 'http://places.example.org/models/resnet18.pth.tar'
        self.set_content(f'Weights: [ResNet18]({http}) Code and weights: MIT License.', [http.replace('http:', 'https:')])
        artifact = dict(self.artifact, filename='resnet18.pth.tar', url=http, quote=f'Weights: [ResNet18]({http})')
        for bad in (dict(artifact, quote='Weights:'), dict(artifact, url='http://other.example.org/resnet18.pth.tar')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Downloads(self.workspace,self.settings).plan('Qtest','checkpoint','fit',[bad],self.licenses)
        plan = self.service.plan('Qtest','checkpoint','fit',[artifact],self.licenses)
        saved = json.loads((self.workspace/'download_plans.json').read_text())['Qtest']['artifacts'][0]['source']
        self.assertEqual(saved, dict(kind='http', url=http))
        fresh = Downloads(self.workspace,self.settings)  # a restart re-registers the host from the saved plan
        with patch.object(fresh.transport,'open',side_effect=lambda url:(fresh.transport.policy.url(url), body(b'w',1))[1]):
            fresh.start(plan['plan_id']); self.assertEqual(fresh.status(plan['plan_id'],20)['status'],'complete')
        with self.assertRaises(ValueError):
            fresh.transport.policy.url('http://unrelated.example.org/model.pth')

    def test_bare_drive_file_id_in_quote_is_citable(self):
        self.set_content("gdown.download(id='1AbCdEfGhIjKlMnOp', output='pretrain.model') Code and weights: MIT License.")
        artifact = dict(self.artifact, filename='pretrain.model', quote="gdown.download(id='1AbCdEfGhIjKlMnOp'",
                        url='https://drive.google.com/uc?id=1AbCdEfGhIjKlMnOp')
        self.service.plan('Qtest','checkpoint','fit',[artifact],self.licenses)
        for bad in (dict(artifact, url='https://drive.google.com/uc?id=1ZzZzZzZzZzZzZzZz'),
                    dict(artifact, url='https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.service.plan('Qtest','checkpoint','fit',[bad],self.licenses)

    SCRIPT = ('# Download a checkpoint (e.g., model_seq2 or model_seq8)\n'
              'BASE_URL="https://files.example.org/models/checkpoints/"\nmodel_name=$1\n'
              'MODEL="${model_name}.tar.gz"\nwget -P out $BASE_URL$MODEL\nCode and weights: MIT License.')

    def test_url_composed_from_pieces_of_one_document_is_citable_and_confirmed(self):
        base = 'https://files.example.org/models/checkpoints/'
        self.set_content(self.SCRIPT, [base])
        artifact = dict(self.artifact, filename='model_seq8.tar.gz', url=base + 'model_seq8.tar.gz',
                        quote='MODEL="${model_name}.tar.gz"')
        opened = []
        with patch.object(self.service.transport, 'open', side_effect=lambda url: (opened.append(url), body(b'w', 1))[1]):
            plan = self.service.plan('Qtest', 'seq8', 'fit', [artifact], self.licenses)
        self.assertEqual(opened, [base + 'model_seq8.tar.gz'])  # existence confirmed before planning
        saved = json.loads((self.workspace/'download_plans.json').read_text())['Qtest']['artifacts'][0]
        self.assertEqual(saved['source'], dict(kind='https', url=base + 'model_seq8.tar.gz'))
        self.assertTrue(saved['documentation']['url_composed_from_document'])
        self.assertEqual(plan['files'][0]['filename'], 'model_seq8.tar.gz')

    def test_composed_url_rejects_invented_or_missing_pieces(self):
        base = 'https://files.example.org/models/checkpoints/'
        self.set_content(self.SCRIPT, [base])
        ok = dict(self.artifact, filename='model_seq8.tar.gz', quote='MODEL="${model_name}.tar.gz"')
        bad_urls = (base + 'model_seq16.tar.gz',              # name not in the document
                    base + 'model_seq8.zip',                  # extension not in the document
                    base + 'sub/model_seq8.tar.gz',           # extra path segment
                    'https://files.example.org/models/model_seq8.tar.gz',  # not under the documented link
                    base + 'odel_seq8.tar.gz')                # only part of a documented name
        with patch.object(self.service.transport, 'open', side_effect=lambda url: body(b'w', 1)):
            for url in bad_urls:
                with self.subTest(url=url), self.assertRaises(ValueError):
                    self.service.plan('Qtest', 'seq8', 'fit', [dict(ok, url=url)], self.licenses)
        def missing(url):
            raise ValueError('Artifact server returned HTTP 404; check documented access/license requirements')
        with patch.object(self.service.transport, 'open', side_effect=missing), \
                self.assertRaisesRegex(ValueError, 'could not be confirmed'):
            self.service.plan('Qtest', 'seq8', 'fit', [dict(ok, url=base + 'model_seq8.tar.gz')], self.licenses)
        self.assertFalse(self.service._read())

    def test_composed_url_requires_whole_checkpoint_name_and_literal_base(self):
        base = 'https://files.example.org/models/checkpoints/'
        artifact = dict(self.artifact, filename='model_seq8.tar.gz', url=base + 'model_seq8.tar.gz',
                        quote='MODEL="${model_name}.tar.gz"')
        contents = [self.SCRIPT.replace('model_seq8)', variant + ')')
                    for variant in ('model_seq8-extra', 'model_seq8.v2', 'model_seq80')]
        contents.append(self.SCRIPT.replace(base, 'https://other.example.org/'))
        with patch.object(self.service.transport, 'open') as opened:
            for content in contents:
                self.set_content(content, [base])
                with self.subTest(content=content), self.assertRaises(ValueError):
                    self.service.plan('Qtest', 'seq8', 'fit', [artifact], self.licenses)
        opened.assert_not_called()

    def test_composed_download_reuses_literal_url_cache_and_requires_license(self):
        base = 'https://files.example.org/models/checkpoints/'
        url = base + 'model_seq8.tar.gz'
        self.set_content(self.SCRIPT, [base])
        artifact = dict(self.artifact, filename='model_seq8.tar.gz', url=url,
                        quote='MODEL="${model_name}.tar.gz"')
        with patch.object(self.service.transport, 'open') as opened:
            for licenses in ([], [dict(self.licenses[0], quote='An invented license statement')]):
                with self.subTest(licenses=licenses), self.assertRaises(ValueError):
                    self.service.plan('Qtest', 'seq8', 'fit', [artifact], licenses)
        opened.assert_not_called()

        # A literal URL and a composed URL identify the same file in the model store.
        cached = self.service.store.acquire(dict(kind='https', url=url), artifact['filename'], lambda: body())
        with patch.object(self.service.transport, 'open', side_effect=lambda url: body()) as opened:
            plan = self.service.plan('Qtest', 'seq8', 'fit', [artifact], self.licenses)
            self.service.start(plan['plan_id'])
            self.assertEqual(self.service.status(plan['plan_id'], 20)['status'], 'complete')
        opened.assert_called_once_with(url)  # planning checks existence; transfer reuses cached bytes
        file = self.service.submit()['models'][0]['files'][0]
        self.assertTrue(file['reused'])
        self.assertEqual(file['local_path'], cached['local_path'])

    def test_composed_url_cannot_use_an_agent_authored_document_change(self):
        base = 'https://files.example.org/models/checkpoints/'
        self.set_content(self.SCRIPT, [base])
        data = self.service.research._read()
        data['documents']['Dtest']['content'] += '\nmodel_seq16'  # hash deliberately unchanged
        atomic_json(self.workspace/'model_repositories.json', data)
        artifact = dict(self.artifact, filename='model_seq16.tar.gz', url=base + 'model_seq16.tar.gz',
                        quote='MODEL="${model_name}.tar.gz"')
        with patch.object(self.service.transport, 'open') as opened, \
                self.assertRaisesRegex(ValueError, 'documentation changed'):
            self.service.plan('Qtest', 'seq16', 'fit', [artifact], self.licenses)
        opened.assert_not_called()

    def test_composed_url_pieces_must_come_from_the_same_document(self):
        base = 'https://files.example.org/models/checkpoints/'
        names = 'Available checkpoints: model_seq8 (MODEL="${model_name}.tar.gz"). Code and weights: MIT License.'
        self.set_content('BASE_URL="' + base + '" wget $BASE_URL$MODEL', [base])  # the link, but no names
        other = dict(document_id='Dother', repository_id='Qtest', path='README.md', url='x', content=names,
                     links=[], sha256=hashlib.sha256(names.encode()).hexdigest())
        atomic_json(self.workspace/'model_repositories.json', dict(repositories={'Qtest': self.repo},
                    documents={'Dtest': self.doc, 'Dother': other}, history=[]))
        artifact = dict(self.artifact, filename='model_seq8.tar.gz', url=base + 'model_seq8.tar.gz',
                        quote='wget $BASE_URL$MODEL')
        licenses = [dict(self.licenses[0], document_id='Dother')]
        with patch.object(self.service.transport, 'open', side_effect=lambda url: body(b'w', 1)):
            for doc_id in ('Dtest', 'Dother'):
                with self.subTest(doc=doc_id), self.assertRaises(ValueError):
                    self.service.plan('Qtest', 'seq8', 'fit', [dict(artifact, document_id=doc_id,
                        quote='wget $BASE_URL$MODEL' if doc_id == 'Dtest' else 'Available checkpoints: model_seq8')],
                        licenses)

    def test_model_id_composed_in_code_can_be_pinned(self):
        hubconf = ('VARIANTS = {("1.0", "seq8"): "model_v1_seq8"}\n'
                   'path = hf_hub_download(repo_id=f"someone/{model_name}", filename="config.yaml")')
        self.set_content(hubconf)
        research = self.service.research
        pinned = dict(repository_id='Qhub', kind='huggingface', repo_id='someone/model_v1_seq8')
        info = type('Info', (), dict(id='someone/model_v1_seq8'))
        with patch('huggingface_hub.HfApi.model_info', return_value=info) as exists, \
             patch.object(type(research), 'open_repository', return_value=pinned) as opened:
            for bad in ('someone/model_v1_seq16', 'other/model_v1_seq8', 'someone/model_v1'):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    research.follow_model_id('Dtest', bad)
            self.assertEqual(research.follow_model_id('Dtest', 'someone/model_v1_seq8'), pinned)
        exists.assert_called_once()  # the composed id is checked on the Hub before pinning
        opened.assert_called_once_with('https://huggingface.co/someone/model_v1_seq8', 'ball_tracking')

    def test_model_id_pieces_in_different_documents_are_refused(self):
        self.set_content('path = hf_hub_download(repo_id=f"someone/{model_name}")')  # prefix only
        names = 'VARIANTS = {"seq8": "model_v1_seq8"}'
        other = dict(document_id='Dother', repository_id='Qtest', path='variants.py', url='x', content=names,
                     links=[], sha256=hashlib.sha256(names.encode()).hexdigest())
        atomic_json(self.workspace/'model_repositories.json', dict(repositories={'Qtest': self.repo},
                    documents={'Dtest': self.doc, 'Dother': other}, history=[]))
        research = self.service.research
        with patch('huggingface_hub.HfApi.model_info') as exists:
            for doc_id in ('Dtest', 'Dother'):
                with self.subTest(doc=doc_id), self.assertRaises(ValueError):
                    research.follow_model_id(doc_id, 'someone/model_v1_seq8')
        exists.assert_not_called()

    def test_missing_composed_model_cannot_be_registered(self):
        self.set_content('VARIANTS = {"seq8": "model_v1_seq8"}\n'
                         'path = hf_hub_download(repo_id=f"someone/{model_name}")')
        research = self.service.research
        with patch('huggingface_hub.HfApi.model_info', side_effect=ValueError('model not found')), \
                patch.object(type(research), 'open_repository') as opened:
            with self.assertRaisesRegex(ValueError, 'model not found'):
                research.follow_model_id('Dtest', 'someone/model_v1_seq8')
        opened.assert_not_called()
        self.assertEqual(research.allowed(), {'Qtest'})

    def test_model_loaded_by_id_can_be_pinned_from_quoting_document(self):
        self.set_content("tokenizer = get_tokenlizer('bert-base-uncased') Code and weights: MIT License.")
        research = self.service.research
        pinned = dict(repository_id='Qbert', kind='huggingface', repo_id='google-bert/bert-base-uncased')
        info = type('Info', (), dict(id='google-bert/bert-base-uncased'))
        with patch('huggingface_hub.HfApi.model_info', return_value=info), \
             patch.object(type(research), 'open_repository', return_value=pinned) as opened:
            for bad in ('roberta-base', 'bert-base'):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    research.follow_model_id('Dtest', bad)
            self.assertEqual(research.follow_model_id('Dtest', 'bert-base-uncased'), pinned)
        opened.assert_called_once_with('https://huggingface.co/google-bert/bert-base-uncased', 'ball_tracking')
        self.assertIn('Qbert', research.allowed())

    def test_failed_transfer_cannot_be_submitted_as_success(self):
        plan = self.service.plan('Qtest','checkpoint','fit',[self.artifact],self.licenses)
        with patch.object(self.service.transport,'open',side_effect=ValueError('not public')):
            self.service.start(plan['plan_id']); result = self.service.status(plan['plan_id'],20)
        self.assertEqual(result['status'],'failed')
        with self.assertRaises(ValueError):
            self.service.submit()
        self.service.blocked('Qtest','Access denied','Operator must arrange authorized access')
        self.assertEqual(self.service.submit()['status'],'blocked')

    def test_tampered_document_is_not_valid_download_provenance(self):
        data = self.service.research._read()
        data['documents']['Dtest']['content'] += '\nEdited after research'
        atomic_json(self.workspace/'model_repositories.json',data)
        with self.assertRaisesRegex(ValueError,'documentation changed'):
            self.service.plan('Qtest','checkpoint','fit',[self.artifact],self.licenses)

    def test_interrupted_worker_can_retry_saved_plan(self):
        plan = self.service.plan('Qtest','checkpoint','fit',[self.artifact],self.licenses)
        data = self.service._read();data['Qtest']['status']='running'
        atomic_json(self.service.path,data)
        self.assertEqual(self.service.status(plan['plan_id'])['status'],'interrupted')
        with patch.object(self.service.transport,'open',side_effect=lambda url:body()):
            self.service.start(plan['plan_id'])
            self.assertEqual(self.service.status(plan['plan_id'],20)['status'],'complete')

    def test_hf_metadata_pins_only_requested_files_and_verifies_lfs_hash(self):
        repo = dict(self.repo,kind='huggingface',url='https://huggingface.co/org/model')
        data = self.service.research._read(); data['repositories']['Qtest'] = repo
        atomic_json(self.workspace/'model_repositories.json',data)
        sha = hashlib.sha256(b'hf weights').hexdigest()
        file = Mock(rfilename='weights/model.safetensors',size=10,lfs={'sha256':sha})
        info = Mock(sha='a'*40,siblings=[file])
        artifact = dict(self.artifact,url=None,source_repository_id='Qtest',path=file.rfilename,
                        filename='model.safetensors')
        with patch('huggingface_hub.HfApi') as api:
            api.return_value.model_info.return_value=info
            plan = self.service.plan('Qtest','checkpoint','fit',[artifact],self.licenses)
        file = self.service._read()['Qtest']['artifacts'][0]
        self.assertIn('/resolve/'+'a'*40+'/',file['source']['url'])
        self.assertEqual(file['verified_sha256'],sha)
        self.assertEqual(file['expected_bytes'],10)

    def test_release_assets_are_citable_with_published_digests(self):
        sha = hashlib.sha256(b'release weights').hexdigest()
        link = 'https://github.com/org/model/releases/download/v1/model.pth'
        releases = [dict(tag_name='v1', name='Weights', draft=False, prerelease=False, published_at='2026-01-01',
                         body='Indoor checkpoint', assets=[dict(name='model.pth', size=15, browser_download_url=link,
                         digest='sha256:' + sha), dict(name='demo.mp4', size=9, browser_download_url=link + '.mp4')])]
        with patch.object(self.service.research, '_request_json', return_value=releases) as api:
            listing = self.service.research.releases(repository_id='Qtest')
        self.assertIn('repos/org/model/releases', api.call_args.args[0])
        doc_id = listing['document_id']
        artifact = dict(self.artifact, document_id=doc_id, url=link, quote='model.pth | 15 bytes')
        plan = self.service.plan('Qtest', 'release checkpoint', 'fit', [artifact],self.licenses)
        self.assertEqual(self.service._read()['Qtest']['artifacts'][0]['verified_sha256'], sha)
        with self.assertRaises(ValueError):  # An invented checksum is never accepted.
            self.service.plan('Qtest', 'release checkpoint', 'fit', [dict(artifact, expected_sha256='0' * 64)],self.licenses)
        with patch.object(self.service.transport, 'open', side_effect=lambda url: body(b'release weights', 15)):
            self.service.start(plan['plan_id'])
            self.assertEqual(self.service.status(plan['plan_id'], 20)['status'], 'complete')
        # An assets repository linked from the selected repository's documentation.
        assets = 'https://github.com/org/assets/releases'
        data = self.service.research._read(); doc = data['documents']['Dtest']
        doc['content'] += ' Weights: ' + assets; doc['links'].append(assets)
        doc['sha256'] = hashlib.sha256(doc['content'].encode()).hexdigest()
        atomic_json(self.workspace / 'model_repositories.json', data)
        with patch.object(self.service.research, '_request_json', return_value=releases) as api:
            self.service.research.releases(document_id='Dtest', url=assets)
        self.assertIn('repos/org/assets/releases', api.call_args.args[0])
        with self.assertRaises(ValueError):
            self.service.research.releases(document_id='Dtest', url='https://github.com/org/unlinked')

    def test_drive_folder_listing_gives_file_links(self):
        folder = 'https://drive.google.com/drive/folders/FOLDER1234567'
        data = self.service.research._read(); doc = data['documents']['Dtest']
        doc['content'] += ' Weights folder: ' + folder; doc['links'].append(folder)
        doc['sha256'] = hashlib.sha256(doc['content'].encode()).hexdigest()
        atomic_json(self.workspace / 'model_repositories.json', data)
        entry = ('<div class="flip-entry" id="entry-{0}"><a href="{1}"><div class="flip-entry-title">{2}</div>')
        pages = {'FOLDER1234567': entry.format('SUBFOLDER123', 'https://drive.google.com/drive/folders/SUBFOLDER123', 'tennis'),
                 'SUBFOLDER123': entry.format('FILE12345678', 'https://drive.google.com/file/d/FILE12345678/view', 'best_model.pth')}
        def fetch(policy, url, **kwargs):
            return pages[url.rsplit('=', 1)[1]].encode(), 'html', url, []
        with patch('web_research.fetch_public', side_effect=fetch):
            listing = self.service.research.drive_folder('Dtest', folder)
        link = 'https://drive.google.com/file/d/FILE12345678/view'
        self.assertIn('tennis/best_model.pth', listing['content'])
        artifact = dict(self.artifact, document_id=listing['document_id'], url=link, quote='tennis/best_model.pth',
                        filename='best_model.pth')
        self.assertEqual(self.service.plan('Qtest', 'tennis', 'fit', [artifact],self.licenses)['files'][0]['source']['url'], link)
        with self.assertRaises(ValueError):
            self.service.research.drive_folder('Dtest', 'https://drive.google.com/drive/folders/NOTLINKED123')

    def test_code_only_methods_need_a_verbatim_statement(self):
        statement = 'Use the indoor checkpoint model.pth.'
        with self.assertRaises(ValueError):
            self.service.code_only('Qtest', 'Dtest', 'Nothing is trained; runs on CPU only.', 'tracker only')
        entry = self.service.code_only('Qtest', 'Dtest', statement, 'documented as needing no weights')
        self.assertEqual((entry['status'], entry['files'], entry['code_only']), ('complete', [], True))
        report = self.service.submit()
        self.assertEqual(report['status'], 'complete')
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'video_mcp_inference'))
        from handoff import verify_files
        self.assertEqual(verify_files(report['models'][0], dict(download=self.settings)), [])
        with self.assertRaises(ValueError):
            verify_files(dict(report['models'][0], code_only=False), dict(download=self.settings))

    def test_actual_mcp_schemas_expose_downloads_without_execution_tools(self):
        with patch('acquisition.config',return_value=self.settings):
            server = create_server(self.workspace)
        tools = asyncio.run(server.list_tools())
        names = {tool.name for tool in tools}
        self.assertIn('model_download_plan',names)
        self.assertIn('model_download_start',names)
        self.assertTrue({'model_repository_releases','documentation_drive_folder','model_download_code_only',
                         'model_repository_follow_id'} <= names)
        self.assertNotIn('web_search',names)
        self.assertFalse({'bash','specialist_submit','model_builder_submit','video_frames'} & names)
        schema = next(t.inputSchema for t in tools if t.name=='model_download_plan')
        self.assertIn('artifacts',schema['properties'])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.transport = Transport(self.temp.name)

    def response(self, payload, kind='application/octet-stream'):
        response = io.BytesIO(payload); response.headers=Message()
        response.headers['Content-Type']=kind
        response.headers['Content-Length']=str(len(payload))
        return response

    def test_weight_urls_enabled_dataset_and_private_urls_still_blocked(self):
        policy = self.transport.policy
        policy.url('https://example.org/model.pth.tar')
        for url in ['https://example.org/datasets/model.pth','https://vision-x-nyu.github.io/vstat-site/',
                    'https://huggingface.co/datasets/team/data/resolve/main/model.bin',
                    'https://127.0.0.1/model.pth','https://example.org/clip.mp4']:
            with self.subTest(url=url), self.assertRaises(ValueError):
                policy.url(url)

    def test_google_drive_confirmation_preserves_file_identity(self):
        html = b'<form id="download-form" action="https://drive.usercontent.google.com/download"><input name="id" value="1234567890abcdef"><input name="confirm" value="t"></form>'
        opener=Mock(); opener.open.side_effect=[self.response(html,'text/html'),self.response(b'weights')]
        with patch('transport.build_opener',return_value=opener),patch.object(self.transport.policy,'public_address'):
            with self.transport.open('https://drive.google.com/file/d/1234567890abcdef/view') as (stream,size,meta):
                self.assertEqual(stream.read(),b'weights');self.assertEqual(size,7)
        url=opener.open.call_args_list[1].args[0].full_url
        self.assertIn('id=1234567890abcdef',url)
        self.assertIn('confirm=t',url)

    def test_redirect_drops_hf_credentials_and_blocks_private_targets(self):
        headers = Message();headers['Location']='https://cdn.example.org/model.bin'
        opener=Mock();opener.open.side_effect=[HTTPError('https://huggingface.co/a/b',302,'redirect',headers,None),self.response(b'weights')]
        with patch('transport.build_opener',return_value=opener),patch('huggingface_hub.get_token',return_value='fake-token'),\
             patch.object(self.transport.policy,'public_address'):
            with self.transport.open('https://huggingface.co/a/b/resolve/'+'a'*40+'/model.bin') as (stream,_,__):
                stream.read()
        self.assertIn('Authorization',opener.open.call_args_list[0].args[0].headers)
        self.assertNotIn('Authorization',opener.open.call_args_list[1].args[0].headers)
        headers.replace_header('Location','https://127.0.0.1/private.pth')
        opener.open.side_effect=[HTTPError('https://example.org/a',302,'redirect',headers,None)]
        with patch('transport.build_opener',return_value=opener),patch.object(self.transport.policy,'public_address'),self.assertRaises(ValueError):
            with self.transport.open('https://example.org/a.pth'):
                pass


class HandoffTests(unittest.TestCase):
    setUp = AcquisitionTests.setUp

    def runner(self):
        path=Path(__file__).resolve().parents[2]/'scripts/evaluation/inference/model_downloads.py'
        spec=importlib.util.spec_from_file_location('download_stage_runner',path)
        runner=importlib.util.module_from_spec(spec)
        # Match script execution: sibling modules (including portable's llm_route) are importable.
        with patch.object(sys, 'path', [str(path.parent), *sys.path]):
            spec.loader.exec_module(runner)
        return runner

    def test_probe_selection_rejects_legacy_and_excludes_conditional_by_default(self):
        runner=self.runner()
        trace=self.workspace/'probe_trace';(trace/'workspace').mkdir(parents=True)
        (trace/'workspace'/'model_repositories.json').write_text((self.workspace/'model_repositories.json').read_text())
        candidate=dict(repository_id='Qtest',repository=self.repo,decision='shortlist',requirement_ids=['R1'],
            rationale='Documented fit',weights_availability='available',inputs_and_outputs='frames to ball coordinates',
            training_domain_fit='supported',integration_or_retraining='none')
        # Conditional fit is tested by inference; it only needs documented weights and inference.
        runnable=dict(weights_status='available',weights_citations=['D1'],
                      inference_status='documented',inference_citations=['D1'],
                      license_status='permits_use',license_name='MIT',license_citations=['D1'])
        conditional=dict(candidate,repository_id='Qother',repository=dict(self.repo,repo_id='org/conditional'),
                         decision='conditional',quality=runnable)
        undocumented=dict(conditional,repository_id='Qnoweights',repository=dict(self.repo,repo_id='org/noweights'),
                          quality=dict(runnable,weights_status='unknown'))
        # Public code without a cited license grant is never selected.
        unlicensed=dict(conditional,repository_id='Qnolicense',repository=dict(self.repo,repo_id='org/nolicense'),
                        quality=dict(runnable,license_status='none_found',license_citations=[]))
        row=dict(key='question',index=74,status='complete',trace_dir=str(trace),schema_version=4,
            workflow_version=runner.WORKFLOW_VERSION,quality_policy_version=runner.QUALITY_POLICY_VERSION,
            research_policy_version=runner.RESEARCH_POLICY_VERSION,
            report=dict(requirements=[dict(id='R1',fact_or_event_needed='Ball trajectory')],
                        external_candidates=[candidate,conditional,undocumented,unlicensed]))
        path=self.workspace/'reports.json';atomic_json(path,[row])
        with patch.object(runner,'quality_for',return_value={'eligible':False}):
            # quality_for is not applied to conditional candidates.
            self.assertEqual([c['repository']['repo_id'] for c in
                              runner.select(path,include_conditional=True,models=['org/conditional'])[0]['candidates']],
                             ['org/conditional'])
        with patch.object(runner,'quality_for',return_value={'eligible':True}):
            selected=runner.select(path)
            self.assertEqual([c['repository']['repo_id'] for c in selected[0]['candidates']],['org/model'])
            self.assertEqual([c['repository']['repo_id'] for c in runner.select(path,include_conditional=True)[0]['candidates']],
                             ['org/model','org/conditional'])
            with self.assertRaises(ValueError):runner.select(path,models=['org/model','missing/model'])
            row['schema_version']=3;atomic_json(path,[row])
            with self.assertRaisesRegex(ValueError,'current quality'):runner.select(path)

    def test_handoff_copies_documents_but_no_video_or_answers(self):
        runner=self.runner()
        (self.workspace/'input.mp4').write_bytes(b'secret video')
        (self.workspace/'answers.json').write_text('{"answer": 99}')
        destination=self.workspace/'download_stage'
        row=dict(index=74,key='x',candidates=[dict(repository_id='Qtest',repository=self.repo)],
                 source_workspace=str(self.workspace))
        runner.stage(row,destination)
        self.assertEqual({p.name for p in destination.iterdir()},
                         {'model_repositories.json','download_selection.json'})


if __name__=='__main__':
    unittest.main()
