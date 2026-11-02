"""eating_contest_v1: the person_events family - people followed, timelines, recorded events, counts and order."""
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import people
import evidence_repair  # noqa: E402


class FollowTests(unittest.TestCase):
    def test_each_person_is_followed_from_the_anchor_and_cropped_at_a_fixed_size(self):
        left = lambda k: [10 + k, 20, 50 + k, 100]
        right = lambda k: [200, 20, 240, 100]
        boxes = [[right(k), left(k)] for k in range(20)]
        boxes[7] = [right(7)]                                        # the left person is missed in one frame
        paths = people.follow(boxes, {'L': [dict(frame=10, xy=[30, 60])], 'R': [dict(frame=0, xy=[220, 60])]})
        self.assertEqual(paths['L'][0], left(0))
        self.assertEqual(paths['L'][19], left(19))
        self.assertIsNone(paths['L'][7])
        self.assertTrue(all(b == right(0) for b in paths['R']))
        crops = people.crop_boxes(paths['L'], 320, 180)
        sizes = {(c[2] - c[0], c[3] - c[1]) for c in crops if c}
        self.assertEqual(len(sizes), 1)
        self.assertIsNotNone(crops[7])                               # the running median bridges the gap


class PersonEventTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register = W.setUp, W.tearDown, W.register

    def prepared(self):
        self.flow.start('clip.mp4', 'person_events', 'one burger finished by a contestant, shown empty-mouthed')
        frames = [dict(frame_index=k, seconds=self.inspector._load('clip.mp4')['elapsed'][k]) for k in range(0, 60, 10)]
        view = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px', frames=frames), b'\xff\xd8')
        self.flow.set_people('clip.mp4', [dict(person_id='left', appearance='long hair, black shirt',
                                               anchors=[dict(seconds=frames[1]['seconds'], xy=[30, 30], inspection_id=view)]),
                                          dict(person_id='right', appearance='cap, black shirt',
                                               anchors=[dict(seconds=frames[1]['seconds'], xy=[90, 30], inspection_id=view)])])
        self.assertIn('timeline', [s['step'] for s in self.flow.steps(self.flow.load()) if not s['done']])
        for person in ('left', 'right'):
            for page in range(2):
                iid = self.register('workflow_person_timeline', dict(video_path='clip.mp4', coordinate_system='px',
                                                                      frames=frames), b'\xff\xd8')
                self.flow.record_timeline_page(person, page, 2, iid)
        views = {}
        for person, k in (('left', 10), ('right', 20), ('left', 40)):
            elapsed = self.inspector._load('clip.mp4')['elapsed']
            f = [dict(frame_index=i, seconds=elapsed[i]) for i in range(k - 2, k + 3)]
            iid = self.register('workflow_person_frames', dict(video_path='clip.mp4', coordinate_system='px', frames=f), b'\xff\xd8')
            self.flow.record_person_view(iid, person)
            views[(person, k)] = (iid, elapsed[k])
        return views

    def test_events_need_a_frames_view_of_that_person_showing_them(self):
        views = self.prepared()
        iid, t = views[('left', 10)]
        with self.assertRaises(ValueError):   # a view of the other person
            self.flow.person_events('clip.mp4', [dict(person='right', seconds=t, inspection_id=iid, cue='empty mouth',
                                                      note='shows the judge')])
        with self.assertRaises(ValueError):   # a time outside the view
            self.flow.person_events('clip.mp4', [dict(person='left', seconds=t + 5, inspection_id=iid, cue='empty mouth',
                                                      note='shows the judge')])

    def test_counts_and_order_are_computed_from_the_record(self):
        views = self.prepared()
        record = [dict(person=p, seconds=views[(p, k)][1], inspection_id=views[(p, k)][0], cue='empty mouth shown',
                       note='then takes the next one') for p, k in (('left', 10), ('right', 20), ('left', 40))]
        self.flow.person_events('clip.mp4', record)
        with self.assertRaises(ValueError):   # replacing the record needs a reason
            self.flow.person_events('clip.mp4', record)
        self.assertEqual(self.flow.answer('clip.mp4', 'person_count', labels=['left'])['answer'], '2')
        self.assertEqual(self.flow.answer('clip.mp4', 'total')['answer'], '3')
        with self.assertRaises(ValueError):   # an option whose order differs from the record
            self.flow.answer('clip.mp4', 'order_option', labels=['right', 'left', 'left'], value='C')
        self.assertEqual(self.flow.answer('clip.mp4', 'order_option', labels=['left', 'right', 'left'], value='A')['answer'], 'A')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: A')['status'], 'accepted')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: C')['status'], 'needs_repair')


if __name__ == '__main__':
    unittest.main()
