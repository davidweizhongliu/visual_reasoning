"""v5 cache grouping by domain words: no video details in keys, and lookups match on shared words."""
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ranked_report  # noqa: E402,F401  (installs domain-word grouping in this process)
import domain_words as d  # noqa: E402
import model_library  # noqa: E402


class DomainWordTests(unittest.TestCase):
    def test_no_names_numbers_or_abbreviations(self):
        self.assertEqual(d.coarse_domain('Indoor volleyball, Tokyo 2023 final, VNL broadcast'), 'broadcast final volleyball')
        self.assertEqual(d.coarse_domain('first-person wall painting'), 'first-person painting wall')
        self.assertEqual(d.coarse_domain('Wimbledon final on grass'), 'final grass')
        self.assertEqual(d.coarse_domain('other'), '')
        self.assertEqual(len(d.words('one two three four five six seven eight nine')), d.MAX_WORDS)

    def test_order_insensitive_and_shared_words(self):
        self.assertEqual(d.coarse_domain('cups stacking hands'), d.coarse_domain('hands stacking cups'))
        self.assertEqual(d.shared('cups hands stacking table', 'cups pouring'), {'cups'})
        self.assertEqual(d.shared('', 'cups'), set())

    def test_installed_in_this_process_only(self):
        self.assertIs(model_library.coarse_domain, d.coarse_domain)
        out = subprocess.run([sys.executable, '-c', 'import sys; sys.path[:0]=sys.argv[1:3]; import model_library; '
                              'print(model_library.coarse_domain("tennis broadcast"))',
                              str(HERE.parent / 'video_mcp_probe'), str(HERE.parent / 'video_mcp_v2')],
                             capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, 'tennis')


if __name__ == '__main__':
    unittest.main()
