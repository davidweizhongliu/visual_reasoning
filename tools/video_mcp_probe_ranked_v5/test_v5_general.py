"""v5: the research guidance is domain-general (no sports examples, gaps beyond measurement, localisers allowed),
the capability vocabulary covers general video understanding, and the change is process-local."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ranked_report as r  # noqa: E402
import research  # noqa: E402


class GeneralGuidanceTests(unittest.TestCase):
    def test_no_sport_or_benchmark_wording(self):
        text = r.GUIDANCE.lower()
        for word in ('volleyball', 'basketball', 'tennis', 'player', 'ball tracker', 'page flip', 'video-index',
                     'aotbench', 'time revers', 'reverse'):
            self.assertNotIn(word, text, word)

    def test_gap_kinds_and_localisers(self):
        g = r.GUIDANCE
        for phrase in ('MEASURING', 'RECOGNISING', 'LOCATING', 'temporal grounding / moment retrieval',
                       'must first be located', 'measure, recognise or locate'):
            self.assertIn(phrase, g)
        self.assertNotIn('that gap must be a measurement', g)
        self.assertIn('General-purpose vision-language or video-language chat', g)   # chat models still excluded

    def test_capabilities_extended_in_process(self):
        for cap in ('temporal_grounding', 'video_retrieval', 'shot_boundary_detection', 'fine_grained_recognition',
                    'other', 'ball_tracking', 'pose'):
            self.assertIn(cap, research.CAPABILITIES)
        out = subprocess.run([sys.executable, '-c', 'import sys; sys.path[:0]=[sys.argv[1], sys.argv[2]]; '
                              'import research; print("temporal_grounding" in research.CAPABILITIES)',
                              str(HERE.parent / 'video_mcp_probe'), str(HERE.parent / 'video_mcp_v2')],
                             capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, 'False')   # other stages and the v4 research keep the original list

    def test_base_edits_all_applied(self):
        for old, new in r.V5_BASE_EDITS:
            self.assertNotIn(old, r.GUIDANCE)
            self.assertIn(new, r.GUIDANCE)

    def test_agent_limits_include_locating(self):
        self.assertRegex(r.AGENT_TOOLS['answering_model_vision'], r'finding where in a long video')


if __name__ == '__main__':
    unittest.main()
