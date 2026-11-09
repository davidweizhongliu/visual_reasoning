"""bouldering_v1 (unchanged in v2; in v9 the answer waits for the limb timelines): the contact_ledger family - holds, follow pages, candidate rows, touch verdicts, answer."""
import unittest

import numpy as np

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import holds
import evidence_repair  # noqa: E402


class LedgerTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview

    def prepared(self):
        from video import VideoInspector  # noqa: F401
        self.flow.start('clip.mp4', 'contact_ledger', 'one placement of a hand or foot onto a lit hold')
        self.overview()
        _, metadata, jpeg = base.inspect_event_strips(self.inspector, 'clip.mp4', [dict(start_seconds=0.9, end_seconds=1.1, name='a')],
                                                      None, 0, 6, False, 0, 120)
        view = self.register('video_event_strips', metadata, jpeg)
        self.flow.set_holds('clip.mp4', [dict(hold_id='H1', appearance='lit hold on the left',
                                              anchors=[dict(seconds=1.0, xy=[30, 30], inspection_id=view)]),
                                         dict(hold_id='H2', appearance='lit hold on the right',
                                              anchors=[dict(seconds=1.0, xy=[90, 30], inspection_id=view)])])
        state = self.flow.load(); state['ledger'].update(follow_pages=1, follow_seen=[0]); self.flow.save(state)
        rows = [dict(hold='H1', limb='right hand', start_seconds=0.5, end_seconds=1.0, closest_seconds=0.8),
                dict(hold='H1', limb='right hand', start_seconds=1.2, end_seconds=1.6, closest_seconds=1.4),
                dict(hold='H1', limb='left foot', start_seconds=2.0, end_seconds=2.5, closest_seconds=2.2),
                dict(hold='H2', limb='left hand', start_seconds=3.0, end_seconds=3.3, closest_seconds=3.1)]
        state = self.flow.load()
        state['ledger'].update(rows=[dict(r, event=f'T{n + 1:02d}') for n, r in enumerate(rows)], candidates_done=True, views={})
        self.flow.save(state)
        views = {}
        for r in self.flow.load()['ledger']['rows']:
            _, indices = self.flow.touch_window('clip.mp4', r['event'])
            frames = [dict(frame_index=i, seconds=self.inspector._load('clip.mp4')['elapsed'][i], event=r['event']) for i in indices]
            iid = self.register('workflow_touch_frames', dict(video_path='clip.mp4', coordinate_system='px', frames=frames), b'\xff\xd8')
            self.flow.record_touch_view(iid, r['event']); views[r['event']] = (iid, frames)
        return views

    def test_ledger_counts_new_touches_per_hold(self):
        views = self.prepared()
        # bouldering_v9: the touch review is optional; the limb track and timelines are the required steps.
        self.assertEqual([s['step'] for s in self.flow.steps(self.flow.load()) if not s['done']], ['limb_track', 'timelines'])
        t1, f1 = views['T01']
        with self.assertRaises(ValueError):  # a new touch needs a frame of its own view
            self.flow.touch_review('clip.mp4', [dict(event='T01', inspection_id=t1, decision='new touch',
                                                     limb_seen='right hand', touch_seconds=9.0, note='hand on the hold')])
        with self.assertRaises(ValueError):  # a view of another row cannot be cited
            self.flow.touch_review('clip.mp4', [dict(event='T01', inspection_id=views['T02'][0], decision='no touch',
                                                     note='hand passes by')])
        self.flow.touch_review('clip.mp4', [
            dict(event='T01', inspection_id=t1, decision='new touch', limb_seen='right hand', touch_seconds=f1[3]['seconds'],
                 note='hand placed on the hold'),
            dict(event='T02', inspection_id=views['T02'][0], decision='continues touch', continues_event='T01',
                 note='hand stays on the hold'),
            dict(event='T03', inspection_id=views['T03'][0], decision='new touch', limb_seen='left foot',
                 touch_seconds=views['T03'][1][2]['seconds'], note='foot placed on it, covering the light'),
            dict(event='T04', inspection_id=views['T04'][0], decision='no touch', note='hand passes beside the hold')])
        with self.assertRaises(ValueError):  # continues_event must be an earlier row on the same hold
            self.flow.touch_review('clip.mp4', [dict(event='T04', inspection_id=views['T04'][0], decision='continues touch',
                                                     continues_event='T01', note='same hand stays')], revision_reason='recheck')
        self.assertEqual(self.flow.touch_tally(self.flow.load()), {'H1': 2, 'H2': 0})
        # bouldering_v9: the answer comes from the limb timelines (test_bouldering_v9), so it waits for them.
        self.assertIsNone(self.flow.answer('clip.mp4', 'max_touches')['answer'])
        self.assertNotEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: 2')['status'], 'accepted')


class GeometryTests(unittest.TestCase):
    def test_candidates_use_shin_lengths_and_join_frames(self):
        video = dict(elapsed=[i / 30 for i in range(30)], height=200)
        positions = {'H1': [[100.0, 100.0]] * 30}
        rows = []
        for i in range(30):
            near = 10 <= i < 20
            rows.append(dict(shin=40.0, **{l: ([105.0, 100.0, 0.9] if (l == 'right foot' and near) else [10.0, 10.0, 0.9])
                                           for l in holds.LIMBS}))
        found = holds.candidates(video, positions, rows)
        self.assertEqual([(c['limb'], c['start_seconds'], c['end_seconds']) for c in found], [('right foot', 0.333, 0.633)])
        self.assertAlmostEqual(found[0]['closest_shin_lengths'], 0.12, places=2)


if __name__ == '__main__':
    unittest.main()
