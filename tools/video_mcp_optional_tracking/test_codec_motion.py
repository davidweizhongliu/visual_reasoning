"""Real codec exports, reference conventions, MCP images and trace persistence."""
import asyncio
import base64
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from codec_motion import forward_offsets, inspect_codec_motion, vectors_for_frame
from video import VideoInspector
from video_evidence import preserve_evidence


class CodecMotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='test-codec-motion-')
        cls.root = Path(cls.tmp.name)
        cls.work = cls.root/'work'
        cls.work.mkdir()
        background = np.random.default_rng(7).integers(15,80,(96,160,3),dtype=np.uint8)
        texture = np.random.default_rng(8).integers(120,255,(24,24,3),dtype=np.uint8)
        for i in range(16):
            pixels = background.copy()
            pixels[30:54,20+4*i:44+4*i] = texture
            Image.fromarray(pixels).save(cls.root/f'{i:03d}.png')
        source = ['ffmpeg','-v','error','-threads','1','-framerate','10','-i',str(cls.root/'%03d.png')]
        subprocess.run(source+['-c:v','libx264','-pix_fmt','yuv420p','-crf','12','-g','12',
                       '-bf','2','-x264-params','b-adapt=0:scenecut=0','-threads','1',
                       str(cls.work/'clip.mp4')],check=True,timeout=30)
        subprocess.run(source+['-vf','setpts=if(lt(N\\,8)\\,N\\,2*N-8)/(10*TB)',
                       '-vsync','vfr','-c:v','ffv1','-threads','1',str(cls.work/'vfr.mkv')],check=True,timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.inspector = VideoInspector(self.work)

    def test_reference_direction_subpixel_scale_and_residual(self):
        rows = np.array([(-1,8,-4,4),(1,8,-4,4)],
                        dtype=[('source','i4'),('motion_x','i4'),('motion_y','i4'),('motion_scale','u2')])
        np.testing.assert_equal(forward_offsets(rows),[[-2,1],[2,-1]])
        frame = dict(vectors=[[-1,8,8,12,10,10,10,8,-4,4]],
                     median_forward_offset={'-1':[-1,.5]})
        self.assertEqual(vectors_for_frame(frame,'raw')[0]['display_offset_xy'],[-2,1])
        self.assertEqual(vectors_for_frame(frame,'residual')[0]['display_offset_xy'],[-1,.5])
        rows['motion_scale'][0] = 0
        with self.assertRaises(ValueError):
            forward_offsets(rows)

    def test_real_h264_b_frames_and_unscaled_report(self):
        pages, summary, temporal = inspect_codec_motion(self.inspector,'clip.mp4',
            frame_count=12,roi=[10,20,110,70],vector_view='raw',max_arrows=1,arrow_gain=8,zoom=3)
        self.assertEqual(summary['status'],'vectors_available')
        self.assertEqual(len(pages),3)
        frames = summary['temporal_summary']
        self.assertEqual([f['frame_index'] for f in frames],list(range(12)))
        self.assertIn('B',{f['picture_type'] for f in frames})
        self.assertEqual(frames[0]['roi_vector_count'],0)
        self.assertTrue(any(f['eligible_arrow_count'] > f['arrows_shown'] for f in frames))
        with gzip.open(self.work/summary['codec_report_path'],'rt') as stream:
            report = json.load(stream)
        self.assertEqual(report['source_video'],'clip.mp4')
        self.assertEqual(sum(len(f['vectors']) for f in report['frames']),sum(f['roi_vector_count'] for f in frames))
        self.assertEqual({int(np.sign(v[0])) for f in report['frames'] for v in f['vectors']},{-1,1})
        for meta,data in pages:
            with Image.open(io.BytesIO(data)) as sheet:
                self.assertEqual(sheet.size,(meta['sheet_width'],meta['sheet_height']))
                for frame in meta['frames']:
                    self.assertEqual(frame['roi'],[10,20,110,70])
                    self.assertEqual(frame['rendered_scale_xy'],[3,3])
                    self.assertLessEqual(frame['annotated_sheet_box'][3],sheet.height)
        with Image.open(io.BytesIO(temporal)) as image:
            self.assertGreater(image.width,600)

    def test_nonexporting_codec_keeps_vfr_timestamps(self):
        pages, summary, _ = inspect_codec_motion(self.inspector,'vfr.mkv',start_frame=6,frame_count=6)
        self.assertEqual(summary['status'],'no_exported_vectors')
        np.testing.assert_allclose([f['seconds'] for f in summary['temporal_summary']],[.6,.7,.8,1,1.2,1.4])
        self.assertTrue(all(f['roi_vector_count']==0 for f in summary['temporal_summary']))
        self.assertEqual(len(pages),2)

    def test_filtered_arrows_are_distinct_from_missing_vectors(self):
        _, summary, _ = inspect_codec_motion(self.inspector,'clip.mp4',frame_count=4,min_magnitude=1000)
        self.assertEqual(summary['status'],'vectors_available')
        self.assertTrue(all(f['arrows_shown']==0 for f in summary['temporal_summary']))
        self.assertTrue(any(f['roi_vector_count']>0 for f in summary['temporal_summary']))

    def test_invalid_inputs_and_workspace_escape(self):
        cases = [dict(frame_count=1),dict(frame_count=25),dict(start_frame=15,frame_count=4),
                 dict(roi=[0,0,200,96]),dict(roi=[0,0,0,10]),dict(vector_view='flow'),
                 dict(min_magnitude=float('nan')),dict(max_arrows=0),dict(arrow_gain=9),dict(zoom=0)]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                inspect_codec_motion(self.inspector,'clip.mp4',**args)
        (self.root/'outside.mp4').write_bytes(b'not video')
        with self.assertRaisesRegex(ValueError,'workspace'):
            inspect_codec_motion(self.inspector,'../outside.mp4')

    def test_timeline_disagreement_and_timeout_fail_closed(self):
        self.inspector.info('clip.mp4')
        bad = dict(frames=[dict(frame_index=0,pts_seconds=99,width=160,height=96)])
        with patch.object(self.inspector,'_run',return_value=json.dumps(bad).encode()):
            with self.assertRaisesRegex(ValueError,'timeline'):
                inspect_codec_motion(self.inspector,'clip.mp4',frame_count=2)
        with patch.object(self.inspector,'_run',side_effect=ValueError('Video command exceeded 30 seconds')):
            with self.assertRaisesRegex(ValueError,'exceeded'):
                inspect_codec_motion(self.inspector,'clip.mp4',frame_count=2)

    def test_stdio_and_preservation_reject_tampered_report(self):
        async def check():
            params = StdioServerParameters(command=sys.executable,args=[
                str(Path(__file__).with_name('server.py')),'--workspace',str(self.work)],env=dict(os.environ))
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    initialized = await session.initialize()
                    self.assertIn('video_codec_motion',initialized.instructions)
                    result = await session.call_tool('video_codec_motion',dict(
                        video_path='clip.mp4',start_frame=1,frame_count=5,roi=[10,20,110,70]))
                    self.assertFalse(result.isError,result)
                    self.assertEqual([c.type for c in result.content],['text','image']*3)
                    metadata = [json.loads(c.text) for c in result.content if c.type=='text']
                    self.assertIn('inspection_id',metadata[0])
                    self.assertNotIn('inspection_id',metadata[-1])
                    recorded = await session.call_tool('video_evidence_record',dict(video_path='clip.mp4',
                        action='record',start_frame=1,end_frame=1,assessment='supported',
                        observation='A textured patch is visible.',inspection_ids=[metadata[0]['inspection_id']]))
                    self.assertFalse(recorded.isError,recorded)
                    wrong = await session.call_tool('video_evidence_record',dict(video_path='clip.mp4',
                        action='record',start_frame=5,end_frame=5,assessment='supported',
                        observation='A patch is visible.',inspection_ids=[metadata[0]['inspection_id']]))
                    self.assertTrue(wrong.isError)
                    with Image.open(io.BytesIO(base64.b64decode(result.content[1].data))) as image:
                        self.assertEqual(image.width,400)
                    return metadata[0]['codec_report_path']
        relative = asyncio.run(check())
        trace = self.root/'trace'
        trace.mkdir()
        self.assertEqual(preserve_evidence(self.work,trace)['codec_report_count'],1)
        self.assertEqual((trace/relative).read_bytes(),(self.work/relative).read_bytes())
        (self.work/relative).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError,'Codec report changed'):
            preserve_evidence(self.work,trace)


if __name__ == '__main__':
    unittest.main()
