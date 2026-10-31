"""Dense contact sheets: fixed crop, page context tiles, and page reviews counted in the ledger."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from contact_sheet import inspect_contact_sheet, review_contact_sheet
from events import EventLedger
from test_change_events import FRAMES, object_frames, write_sam3, write_video
from video import VideoInspector


class ContactSheetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        frames, boxes = object_frames(np.random.default_rng(0))
        write_video(self.root / 'object.mp4', frames)
        write_sam3(self.root / 'sam3_object', boxes)
        for i, (x0, y0, x1, y1) in enumerate(boxes):  # per-frame boxes as SAM3 writes them
            (self.root / 'sam3_object' / 'frames').mkdir(exist_ok=True)
            (self.root / 'sam3_object' / 'frames' / f'{i:06d}.json').write_text(json.dumps(dict(
                frame_index=i, objects=[dict(object_id=0, track_id='object:0',
                    box_xywh_normalized=[x0 / 240, y0 / 180, (x1 - x0) / 240, (y1 - y0) / 180])])))
        self.inspector = VideoInspector(self.root, timeout=60)
        self.events = EventLedger(self.inspector)

    def tearDown(self):
        self.tmp.cleanup()

    def sheet(self, page, **kw):
        summary, metadata, jpeg = inspect_contact_sheet(self.inspector, 'object.mp4', fps=10,
                                                        results_path='sam3_object', page=page, **kw)
        return summary, self.events.evidence.register('object.mp4', 'video_contact_sheet', metadata, jpeg)

    def test_sheet_crop_covers_the_object_and_later_pages_repeat_a_context_tile(self):
        first, sheet0 = self.sheet(0)
        self.assertEqual(first['pages'], 2)  # 5 s at 10 fps = 51 tiles, 48 per page
        x0, y0, x1, y1 = first['crop']
        self.assertTrue(x0 <= 40 and y0 <= 40 and x1 >= 146 and y1 >= 136)  # object moves 40 -> 50 px
        self.assertEqual([f['tile'] for f in sheet0['frames']][:3], [1, 2, 3])
        summary, metadata, _ = inspect_contact_sheet(self.inspector, 'object.mp4', fps=15, roi=[30, 30, 160, 150], page=1)
        self.assertTrue(metadata['frames'][0]['context'])
        self.assertEqual(metadata['frames'][0]['frame_index'] + 2, metadata['frames'][1]['frame_index'])  # 30 fps / 15
        self.assertEqual(metadata['frames'][1]['tile'], 1)

    def test_page_reviews_count_changes_through_the_ledger(self):
        self.events.contract('object.mp4', 'count', 'strip slides', 0, FRAMES - 1, 'each slide', 'whole clip', 'slides')
        summary, sheet = self.sheet(0)
        review = lambda changes, **kw: review_contact_sheet(self.events, 'object.mp4', summary['sheet_id'],
            sheet['inspection_id'], 0, changes, 'object', 'slide', **kw)
        with self.assertRaisesRegex(ValueError, 'predecessor'):
            review([dict(tile=1, count=1, note='first tile')])
        with self.assertRaisesRegex(ValueError, 'note'):
            review([dict(tile=4, count=1, note='')])
        out = review([dict(tile=4, count=1, note='strip shifted'), dict(tile=9, count=2, note='shifted twice')])
        self.assertEqual((out['counted_changes'], out['unreviewed_pages']), (3, [1]))
        with self.assertRaisesRegex(ValueError, 'revision_reason'):
            review([dict(tile=4, count=1, note='strip shifted')])
        out = review([dict(tile=4, count=1, note='strip shifted')], revision_reason='second look: one shift at #9')
        self.assertEqual(out['counted_changes'], 1)
        included = [e['event_id'] for e in self.events.summary('object.mp4')['events'] if e['decision'] == 'include']
        self.assertEqual(included, [f"{summary['sheet_id'][:6]}-p0-t4"])
        submitted = self.events.submit('object.mp4', 'Changes between neighbouring tiles', 'Every page reviewed',
            operation='count', confidence='medium')
        self.assertEqual(submitted['answer'], '1')

    def test_moving_tiles_are_flagged_and_changes_span_settled_tiles(self):
        self.events.contract('object.mp4', 'count', 'strip slides', 0, FRAMES - 1, 'each slide', 'whole clip', 'slides')
        summary, sheet = self.sheet(0)
        moving = summary['moving_tiles']
        frames = {f['tile']: f for f in sheet['frames']}
        # Each slide (frames 30-33 and 75-78) makes at least one sampled tile move.
        for start in (30, 75):
            self.assertTrue(any(start - 3 <= frames[t]['frame_index'] <= start + 6 for t in moving), (start, moving))
        tile = next(t for t in moving if 27 <= frames[t]['frame_index'] <= 36)
        review = lambda changes: review_contact_sheet(self.events, 'object.mp4', summary['sheet_id'],
            sheet['inspection_id'], 0, changes, 'object', 'slide')
        with self.assertRaisesRegex(ValueError, 'moving'):
            review([dict(tile=tile, count=1, note='strip mid-slide')])
        after = next(t for t in range(tile + 1, 49) if t not in moving)
        before = max(t for t in range(1, tile) if t not in moving)
        review([dict(tile=after, count=1, note='strip shifted')])
        [row] = [e for e in self.events.summary('object.mp4')['events'] if e['decision'] == 'include']
        self.assertEqual((row['start_frame'], row['end_frame']),
                         (frames[before]['frame_index'], frames[after]['frame_index']))

    def test_review_needs_the_viewed_page(self):
        summary, sheet = self.sheet(0)
        with self.assertRaisesRegex(ValueError, 'inspection_id'):
            review_contact_sheet(self.events, 'object.mp4', summary['sheet_id'], 'Inone', 0, [], 'object', 'slide')
        with self.assertRaisesRegex(ValueError, 'page must be'):
            review_contact_sheet(self.events, 'object.mp4', summary['sheet_id'], sheet['inspection_id'], 5, [],
                                 'object', 'slide')


if __name__ == '__main__':
    unittest.main()
