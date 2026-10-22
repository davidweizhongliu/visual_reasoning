"""Documents remain accessible past the provider's tool-output limit."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROBE = Path(__file__).resolve().parent
sys.path[:0] = [str(PROBE), str(PROBE.parent / 'video_mcp_v2')]
from research import ProbeResearch
from document_access import document_page, search_document
from web_research import ResearchBlocked


class DocumentAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.browser = ProbeResearch(Path(self.temp.name))

    def save(self, text, links=None):
        doc = {'document_id': 'Dpaper', 'repository_id': 'Qmodel',
               'sha256': hashlib.sha256(text.encode()).hexdigest(),
               'url': 'https://example.org/paper', 'content': text, 'links': links or []}
        data = self.browser._read(); data['documents']['Dpaper'] = doc; self.browser._save(data)
        return doc

    def test_find_and_read_table_in_middle_of_long_saved_paper(self):
        table = 'Table 2: test performance\nModel | Domain | F1\nMethodA | Indoor | 88.0\nMethodB | Indoor | 84.2\n'
        text = 'Introduction.\n' * 3000 + table + 'References.\n' * 3000
        with patch('research.fetch_public', return_value=(text.encode(), 'text/plain', 'https://example.org/paper', [])):
            first = self.browser.web_read('https://example.org/paper')
        self.assertTrue(first['has_more'])
        self.assertNotIn('Table 2:', first['content'])
        self.assertLess(len(json.dumps(first).encode()), 12000)
        key = first['document_id']
        with patch('research.fetch_public', side_effect=AssertionError('Must not refetch saved text')):
            found = self.browser.document_search(key, 'Table 2:')
            page = self.browser.document_read(key, found['matches'][0]['offset'], 1000)
        self.assertTrue(page['content'].startswith(table))
        self.assertEqual(page['document_id'], key)
        self.assertEqual(page['sha256'], first['sha256'])

    def test_utf8_pages_reconstruct_full_source_without_gaps(self):
        text = ('模型\nModel F1\u00a088.0\n' * 1500)
        doc = self.save(text)
        offset = 0; collected = []
        while offset is not None:
            page = self.browser.document_read('Dpaper', offset, 6000)
            self.assertLessEqual(len(page['content'].encode()), 6000)
            collected.append(page['content']); offset = page['next_offset']
        self.assertEqual(''.join(collected), text)
        self.assertEqual(document_page(doc, len(text))['content'], '')

    def test_search_pages_literal_phrases_across_linebreaks(self):
        doc = self.save(('Metric [F1]\nvalue 88.0\n' * 20))
        offset = 0; found = []
        while offset is not None:
            result = search_document(doc, '[f1] value', offset, 3)
            found.extend(m['offset'] for m in result['matches'])
            offset = result['next_offset']
        self.assertEqual(len(found), 20)
        self.assertEqual(len(set(found)), 20)
        self.assertEqual(search_document(doc, '.*')['matches'], [])

    def test_link_pages_reach_pdf_without_large_outputs_or_blocked_urls(self):
        links = ['https://example.org/' + str(i) + '/' + 'a'*1000 for i in range(11)]
        links += ['https://arxiv.org/pdf/1234.5678', 'https://huggingface.co/datasets/org/data']
        self.save('Model paper', links)
        offset = 0; found = []
        while offset is not None:
            result = self.browser.document_links('Dpaper', offset, 10)
            self.assertLess(len(json.dumps(result).encode()), 6000)
            found.extend(result['links']); offset = result['next_offset']
        self.assertEqual(found, links[:-1])

    def test_unknown_ids_and_invalid_offsets_do_not_expose_files(self):
        self.save('Source text')
        for key in ('../../secret', 'Dmissing'):
            with self.assertRaisesRegex(ValueError, 'Unknown document_id'):
                self.browser.document_read(key)
        for offset in (-1, 1000, True):
            with self.assertRaises(ValueError): self.browser.document_read('Dpaper', offset)
        self.save('VSTAT answer key')
        with self.assertRaises(ResearchBlocked): self.browser.document_search('Dpaper', 'answer')


if __name__ == '__main__':
    unittest.main()
