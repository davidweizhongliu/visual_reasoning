"""v5 footage labels: fixed types from the VSTAT review, types created on the fly, report validation, cache grouping
and matching, and no video details from untyped text."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ranked_report  # noqa: E402,F401  (installs the v5 footage labels)
import footage  # noqa: E402
import model_library  # noqa: E402


class FootageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = dict(os.environ, VR_RESEARCH_CACHE=self.tmp.name)
        self.patch = unittest.mock.patch.dict(os.environ, VR_RESEARCH_CACHE=self.tmp.name)
        self.patch.start()

    def tearDown(self):
        self.patch.stop(); self.tmp.cleanup()

    def test_fixed_types_are_general(self):
        self.assertEqual(len(footage.FOOTAGE_TYPES), 10)
        text = json.dumps(footage.FOOTAGE_TYPES).lower()
        for word in ('vstat', 'video-index', 'tennis', 'volleyball', 'basketball', 'question', 'answer'):
            self.assertNotIn(word, text)

    def test_domain_must_name_a_type_and_plain_activity(self):
        footage.check_domain('first_person: wall painting')
        for bad in ('general', 'first_person:', 'made_up_type: painting', 'first_person: Wall painting',
                    'first_person: painting in 2024', 'first_person: one two three four five six'):
            with self.assertRaises(ValueError, msg=bad):
                footage.check_domain(bad)

    def test_create_type_then_use_it(self):
        with self.assertRaisesRegex(ValueError, 'unknown footage type'):
            footage.check_domain('dashcam_driving: city traffic')
        record = footage.create_type('dashcam_driving', 'A camera fixed behind a vehicle windscreen, facing the road '
                                     'ahead while the vehicle moves.', 'first_person needs the actor in view; '
                                     'everyday_scene is not mounted on a vehicle.')
        self.assertEqual(record['name'], 'dashcam_driving')
        footage.check_domain('dashcam_driving: city traffic')
        self.assertIn('dashcam_driving', footage.all_types())
        self.assertEqual(footage.coarse_domain('dashcam_driving: city traffic'), 'dashcam_driving:city traffic')
        stored = json.loads((Path(self.tmp.name) / 'footage_types.json').read_text())
        self.assertIn('dashcam_driving', stored['types'])

    def test_create_type_refusals(self):
        good_def = 'A camera fixed behind a vehicle windscreen, facing the road ahead while the vehicle moves.'
        why = 'No existing type is mounted on a moving vehicle facing forward.'
        for name, definition, reason, msg in (
                ('Dashcam', good_def, why, 'snake_case'), ('first_person', good_def, why, 'already exists'),
                ('person_first', good_def, why, 'duplicates'), ('dashcam_driving', 'short', why, 'definition'),
                ('dashcam_driving', good_def, 'none', 'why_no_existing_fits'),
                ('dashcam_driving', good_def + ' The answer is option B.', why, 'no numbers, questions')):
            with self.assertRaisesRegex(ValueError, msg):
                footage.create_type(name, definition, reason)

    def test_untyped_text_keeps_only_preset_word(self):
        self.assertEqual(footage.coarse_domain('Indoor volleyball, Tokyo 2023 final'), 'unknown:volleyball')
        self.assertEqual(footage.coarse_domain('indoor_volleyball'), 'unknown:volleyball')   # pre-v5 stored key
        self.assertEqual(footage.coarse_domain('other'), 'unknown:')
        self.assertEqual(footage.coarse_domain('unknown:volleyball'), 'unknown:volleyball')  # idempotent

    def test_matching_prefers_type_then_activity(self):
        self.assertEqual(footage.match('first_person:wall painting', 'first_person:wall painting'), 'same_type_and_activity')
        self.assertEqual(footage.match('first_person:wall painting', 'first_person:cooking'), 'same_type')
        self.assertEqual(footage.match('first_person:wall painting', 'tabletop_closeup:painting'), 'same_activity')
        self.assertIsNone(footage.match('first_person:wall painting', 'unknown:'))
        self.assertIsNone(footage.match('unknown:', 'unknown:'))

    def test_patch_is_process_local(self):
        self.assertIs(model_library.coarse_domain, footage.coarse_domain)
        import subprocess
        out = subprocess.run([sys.executable, '-c', 'import sys; sys.path[:0]=sys.argv[1:3]; import model_library; '
                              'print(model_library.coarse_domain("tennis broadcast"))',
                              str(HERE.parent / 'video_mcp_probe'), str(HERE.parent / 'video_mcp_v2')],
                             capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, 'tennis')   # other pipelines keep the pre-v5 buckets


if __name__ == '__main__':
    unittest.main()
