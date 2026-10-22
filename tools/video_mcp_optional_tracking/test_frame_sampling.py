"""Selection edge cases and real multi-sheet MCP evidence provenance."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from frame_sampling import select_frames
from video import VideoInspector


def video(times):
    return dict(elapsed=times, duration_seconds=times[-1]+0.1)


class SelectionTest(unittest.TestCase):
    def test_overview_scales_with_duration_and_reports_cap(self):
        source = video([i/10 for i in range(601)])
        frames, meta = select_frames(source)
        self.assertEqual(frames, list(range(0,601,20)))
        self.assertEqual(meta['actual_max_sample_gap_seconds'], 2)
        self.assertFalse(meta['automatic_budget_capped'])
        frames, meta = select_frames(video(list(range(601))))
        self.assertEqual(len(frames),48)
        self.assertEqual((frames[0],frames[-1]),(0,600))
        self.assertTrue(meta['automatic_budget_capped'])
        self.assertGreater(meta['actual_max_sample_gap_seconds'],2)

    def test_uniform_uses_actual_timestamps_and_legacy_count(self):
        frames, _ = select_frames(video([0,.2,.6,1]), start_seconds=.5, end_seconds=1, count=3)
        self.assertEqual(frames,[2,3])
        frames, _ = select_frames(video([0,.1,.2,.3,8,9,10]), count=3)
        self.assertEqual(frames,[0,4,6])

    def test_sequence_is_consecutive_even_with_irregular_timestamps(self):
        source = video([0,.1,.2,1,3,7,8,10])
        frames, meta = select_frames(source, mode='sequence', center_seconds=3, count=4)
        self.assertEqual(frames,[2,3,4,5])
        self.assertEqual(meta['next_start_frame'],6)
        self.assertEqual(meta['omitted_frame_ranges'],[[0,1],[6,7]])
        frames, _ = select_frames(source, mode='sequence', center_seconds=10, count=4)
        self.assertEqual(frames,[4,5,6,7])
        frames, _ = select_frames(source, mode='sequence', start_seconds=.2, end_seconds=7, count=48)
        self.assertEqual(frames,[2,3,4,5])

    def test_refinement_adds_new_frames_in_largest_time_gaps(self):
        source = video([0,1,2,3,4,5,6,7,8])
        frames, meta = select_frames(source, mode='refine', previous_frame_indices=[0,8], count=3)
        self.assertEqual(frames,[2,4,6])
        self.assertEqual(meta['remaining_ranges_between_anchors'],[[1,1],[3,3],[5,5],[7,7]])
        self.assertIn([0,1],meta['omitted_frame_ranges'])  # anchors were not displayed
        frames, _ = select_frames(source, mode='refine', previous_frame_indices=[0,2,4,6,8], count=48)
        self.assertEqual(frames,[1,3,5,7])
        with self.assertRaisesRegex(ValueError,'No missing frames'):
            select_frames(source, mode='refine', previous_frame_indices=list(range(9)))
        frames, _ = select_frames(video([0,.1,.2,5,9,10]), mode='refine',
                                  previous_frame_indices=[0,2,5], count=1)
        self.assertEqual(frames,[3])

    def test_refine_respects_interval_and_handles_duplicate_pts(self):
        source = video([0,0,0,0,1,2,3])
        frames, _ = select_frames(source, mode='refine', previous_frame_indices=[0,3,6],
                                  start_seconds=0,end_seconds=.5,count=8)
        self.assertEqual(frames,[1,2])

    def test_exact_override_and_short_clip(self):
        frames, meta = select_frames(video([0,.2,.6,1]), frame_indices=[3,1,1],
                                    mode='refine',count=99,start_seconds=-1)
        self.assertEqual(frames,[1,3])
        self.assertEqual(meta['mode'],'explicit')
        frames, _ = select_frames(video([0]))
        self.assertEqual(frames,[0])

    def test_invalid_requests(self):
        source = video([0,.2,.6,1])
        cases = [dict(mode='bad'),dict(count=0),dict(count=49),dict(count=True),
                 dict(overview_spacing_seconds=0),dict(overview_spacing_seconds=float('nan')),
                 dict(start_seconds=.3,end_seconds=.4),dict(frame_indices=[4]),
                 dict(frame_indices=[True]),dict(mode='sequence',center_seconds=2),
                 dict(center_seconds=.5),dict(previous_frame_indices=[0,3]),
                 dict(mode='refine'),dict(mode='refine',previous_frame_indices=[0,0]),
                 dict(mode='refine',previous_frame_indices=[0,4])]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                select_frames(source,**args)


class MultiSheetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='sampling-test-')
        cls.workspace = Path(cls.tmp.name)
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',
                        'testsrc=size=160x100:rate=1:duration=61','-c:v','ffv1','-threads','1',
                        str(cls.workspace/'clip.mkv')],check=True,timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_decodes_once_and_preserves_page_coordinates(self):
        inspector = VideoInspector(self.workspace)
        inspector.info('clip.mkv')
        with patch.object(inspector,'_run',wraps=inspector._run) as run:
            pages = inspector.inspect_frames('clip.mkv',roi=[10,20,90,70])
            self.assertEqual(run.call_count,1)
        self.assertEqual(len(pages),4)
        self.assertEqual([f['frame_index'] for meta,_ in pages for f in meta['frames']],list(range(0,61,2)))
        for number,(meta,_) in enumerate(pages,1):
            self.assertEqual(meta['sheet_number'],number)
            self.assertLessEqual(len(meta['frames']),8)
            for frame in meta['frames']:
                self.assertEqual(frame['roi'],[10,20,90,70])
                self.assertLessEqual(frame['sheet_image_box'][3],meta['sheet_height'])

    def test_stdio_modes_register_only_displayed_frames_per_sheet(self):
        async def check():
            params = StdioServerParameters(command=sys.executable,args=[
                str(Path(__file__).with_name('server.py')),'--workspace',str(self.workspace)],
                env=dict(os.environ))
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    result = await session.call_tool('video_frames',dict(video_path='clip.mkv'))
                    self.assertFalse(result.isError,result)
                    self.assertEqual([c.type for c in result.content],['text','image']*4)
                    metadata = [json.loads(c.text) for c in result.content if c.type=='text']
                    self.assertEqual(len({m['inspection_id'] for m in metadata}),4)
                    # A page's ID must not validate a frame on another page.
                    wrong = await session.call_tool('video_evidence_record',dict(
                        video_path='clip.mkv',action='record',start_frame=60,end_frame=60,
                        observation='A source image.',assessment='supported',
                        inspection_ids=[metadata[0]['inspection_id']]))
                    self.assertTrue(wrong.isError)
                    valid = await session.call_tool('video_evidence_record',dict(
                        video_path='clip.mkv',action='record',start_frame=60,end_frame=60,
                        observation='A source image.',assessment='supported',
                        inspection_ids=[metadata[-1]['inspection_id']]))
                    self.assertFalse(valid.isError,valid)
                    for args,expected in [
                        (dict(mode='sequence',center_seconds=20,count=4),[18,19,20,21]),
                        (dict(mode='refine',previous_frame_indices=[0,8],count=3),[2,4,6]),
                        (dict(frame_indices=[10,2]),[2,10])]:
                        output = await session.call_tool('video_frames',dict(video_path='clip.mkv',**args))
                        self.assertFalse(output.isError,output)
                        self.assertEqual([f['frame_index'] for f in json.loads(output.content[0].text)['frames']],expected)
        asyncio.run(check())


if __name__ == '__main__':
    unittest.main()
