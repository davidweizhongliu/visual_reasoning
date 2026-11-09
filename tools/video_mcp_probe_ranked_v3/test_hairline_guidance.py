"""v3: the hairline-evidence guidance is in the research prompt; everything else equals the v2 guidance.

Offline; no model calls. Run with tools/video_mcp_v2/.venv/bin/python."""
import importlib.util
from pathlib import Path
import re
import sys
import unittest

RANKED = Path(__file__).resolve().parent
sys.path.insert(0, str(RANKED))
import ranked_report as v3

sys.path.insert(0, str(RANKED.parents[1] / 'scripts/evaluation/inference'))
import requirements_probe_ranked_v3 as runner


def load_v2():
    spec = importlib.util.spec_from_file_location('_ranked_report_v2_for_v3_test',
                                                  RANKED.parent / 'video_mcp_probe_ranked_v2' / 'ranked_report.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class HairlineGuidanceTests(unittest.TestCase):
    def test_guidance_text_present(self):
        text = ' '.join(v3.HAIRLINE_GUIDANCE.split())
        for phrase in ('hairline evidence', 'brief contact or near-contact', 'who touched last',
                       'crossing a line or plane', 'a few pixels across', 'through occlusions or crossings',
                       'not reliably judged by viewing frames, even by a strong viewer',
                       'specialised measurement model exists', 'per-frame positions',
                       'measured_best_by "specialised_model"', 'shortlist that model',
                       'remains the choice for coarse, clearly visible observations'):
            self.assertIn(phrase, text)
        self.assertIn(v3.HAIRLINE_GUIDANCE, v3.DECIDING_GUIDANCE)
        self.assertIn(v3.HAIRLINE_GUIDANCE, v3.GUIDANCE)

    def test_no_thresholds(self):
        # The only digit is the "(v3)" version marker in the heading (as v2 marks its sections "(v2)").
        self.assertIsNone(re.search(r'\d', v3.HAIRLINE_GUIDANCE.replace('(v3)', '', 1)))

    def test_placed_in_deciding_step(self):
        g = v3.GUIDANCE
        self.assertLess(g.index('DECIDE WHAT DECIDES THE ANSWER FIRST'), g.index(v3.HAIRLINE_GUIDANCE))
        self.assertLess(g.index(v3.HAIRLINE_GUIDANCE), g.index('DO NOT PREPARE WHAT THE ANSWERING AGENT'))

    def test_only_addition_over_v2(self):
        v2 = load_v2()
        self.assertEqual(v3.GUIDANCE.replace(v3.HAIRLINE_GUIDANCE, '', 1), v2.GUIDANCE)
        self.assertEqual(v3.DECIDING_GUIDANCE.replace(v3.HAIRLINE_GUIDANCE, '', 1), v2.DECIDING_GUIDANCE)

    def test_runner_wires_v3(self):
        self.assertEqual(runner.RANKED, RANKED)
        self.assertEqual(runner.base.PROBE, RANKED)
        self.assertIs(runner.base.GUIDANCE, v3.GUIDANCE)
        self.assertEqual(runner.base.__name__, 'requirements_probe_v3')


if __name__ == '__main__':
    unittest.main()
