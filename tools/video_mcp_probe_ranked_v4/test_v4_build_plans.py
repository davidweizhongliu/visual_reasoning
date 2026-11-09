"""v4: build_custom_measurement plans and their measurement_spec."""
import unittest

import test_ranked_probe
from ranked_report import plans_markdown, validate_report

SPEC = dict(what='Per-frame centre of each marked object, tracked across the whole clip',
            inputs='the question video',
            parameters='start_frame and end_frame of the span to run on',
            output_schema='records per frame with one point per object; series x and y per object',
            validation_plan='Compare drawn points with five frames spread over the clip; a horizontal mirror '
                            'must mirror every x value')


class BuildPlanTests(test_ranked_probe.RankedProbeTests):
    """Reuses the ranked-probe fixture; only the tests defined here run (see load_tests)."""

    def build_plan(self, **spec):
        plan = self.payload['requirement_plans'][0]
        plan.update(status='build_custom_measurement', first_candidate=None, fallback_candidates=[],
                    measurement_spec=dict(SPEC, **spec))
        plan['complementary_tools'] = []
        return self.payload

    def test_build_plan_with_spec_is_valid_and_shown(self):
        self.check_plan(self.build_plan())
        result = validate_report(self.payload, self.root)
        plan = result['report']['requirement_plans'][0]
        self.assertEqual(plan['status'], 'build_custom_measurement')
        self.assertIn('Tool to build', plans_markdown(result['report']))

    def test_build_plan_needs_a_spec(self):
        payload = self.build_plan()
        payload['requirement_plans'][0]['measurement_spec'] = None
        with self.assertRaisesRegex(ValueError, 'needs a measurement_spec'):
            self.check_plan(payload)

    def test_spec_may_not_state_an_answer(self):
        for text in ('If the count is 3 the answer is B', 'this supports option C', 'the expected count is 4'):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, 'states an answer or option'):
                    self.check_plan(self.build_plan(what=SPEC['what'] + '. ' + text))

    def test_no_build_for_a_requirement_current_tools_cover(self):
        payload = self.build_plan()
        payload['requirements'][0]['adequacy'] = 'sufficient'
        with self.assertRaisesRegex(ValueError, 'build only for a gap'):
            self.check_plan(payload)

    def test_build_needs_a_specialised_deciding_observation(self):
        payload = self.build_plan()
        payload['deciding_observations'][0]['measured_best_by'] = 'answering_agent_frames'
        with self.assertRaisesRegex(ValueError, 'specialised_model'):
            self.check_plan(payload)

    def test_routes_kept_and_shown(self):
        result = validate_report(self.build_plan(route_ids=['A']), self.root)
        routes = result['report']['deciding_observations'][0]['routes']
        self.assertEqual([r['route_id'] for r in routes], ['A', 'B'])
        text = plans_markdown(result['report'])
        self.assertIn('route A (specialised_model, medium effort)', text)
        self.assertIn('route B (by_eye, low effort)', text)

    def test_route_may_not_state_a_likely_answer(self):
        payload = self.build_plan()
        payload['deciding_observations'][0]['routes'][1]['observe'] = 'Pattern colour; the likely answer is the second option'
        with self.assertRaisesRegex(ValueError, 'states a likely answer'):
            self.check_plan(payload)

    def test_specialised_observation_needs_a_non_eye_route(self):
        payload = self.build_plan()
        payload['deciding_observations'][0]['routes'] = [payload['deciding_observations'][0]['routes'][1]]
        with self.assertRaisesRegex(ValueError, 'lists no route'):
            self.check_plan(payload)

    def test_spec_route_ids_must_exist(self):
        with self.assertRaisesRegex(ValueError, 'route_ids must name routes'):
            self.check_plan(self.build_plan(route_ids=['Z']))

    def test_spec_only_on_build_plans(self):
        self.payload['requirement_plans'][1]['measurement_spec'] = SPEC
        with self.assertRaisesRegex(ValueError, 'belongs only to build_custom_measurement'):
            self.check_plan(self.payload)


def load_tests(loader, tests, pattern):
    names = [n for n in BuildPlanTests.__dict__ if n.startswith('test_')]
    return unittest.TestSuite(BuildPlanTests(n) for n in names)


if __name__ == '__main__':
    unittest.main()
