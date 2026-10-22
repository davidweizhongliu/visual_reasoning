"""Exact-source, single-track comparison tests using real decoding and MCP transport."""

import asyncio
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

from sam3_inspect import inspect_track
from sam3_results import track_frames
from sam3_jobs import Sam3Jobs
from server import create_server
from sam3_stage import file_sha256
from video import VideoInspector


class TrackInspectionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.results = self.root / 'tracks'
        (self.results/'frames').mkdir(parents=True)
        (self.results/'masks').mkdir()
        for index in range(4):
            pixels = np.full((96,160,3), [30,60,90], dtype=np.uint8)
            masks = np.zeros((2,96,160), dtype=bool)
            masks[0,70:73,120:123] = True
            masks[1,40:43,20+4*index:23+4*index] = True
            pixels[masks.any(axis=0)] = 255
            Image.fromarray(pixels).save(self.root/f'{index:03d}.png')
            np.savez_compressed(self.results/'masks'/f'{index:06d}.npz',
                                track_ids=np.array(['target:7','target:3']), masks=masks)
        subprocess.run(['ffmpeg','-v','error','-threads','1','-framerate','25',
                        '-i',str(self.root/'%03d.png'),'-c:v','ffv1','-threads','1',
                        str(self.root/'clip.mkv')],check=True,timeout=20)
        self.inspector = VideoInspector(self.root)
        self.video = self.inspector._load('clip.mkv')
        for index in range(4):
            frame = dict(frame_index=index, seconds=self.video['elapsed'][index],
                         objects=[dict(track_id='target:3',object_id=3),dict(track_id='target:7',object_id=7)])
            (self.results/'frames'/f'{index:06d}.json').write_text(json.dumps(frame))
        self.manifest = dict(schema_version=2, status='complete', frame_count=4,
                             width=160,height=96,source_sha256=file_sha256(self.root/'clip.mkv'),
                             tracks=[dict(track_id='target:3'),dict(track_id='target:7')])
        (self.results/'manifest.json').write_text(json.dumps(self.manifest))

    def inspect(self, **kwargs):
        return inspect_track(self.inspector,'clip.mkv','tracks','target:3',[0,1,2],**kwargs)

    def test_clean_pixels_selected_mask_only_and_exact_coordinate_mapping(self):
        metadata, jpeg = self.inspect(roi=[0,0,160,96],zoom=2)
        self.assertEqual(metadata['verification_status'],'unverified')
        self.assertEqual([f['frame_index'] for f in metadata['frames']], [0,1,2])
        self.assertEqual([f['seconds'] for f in metadata['frames']], self.video['elapsed'][:3])
        with Image.open(io.BytesIO(jpeg)) as image:
            pixels = np.array(image)
        for i, frame in enumerate(metadata['frames']):
            self.assertEqual(frame['mask_area_pixels'],9)
            self.assertEqual(frame['mask_box_xyxy'],[20+4*i,40,23+4*i,43])
            self.assertEqual(frame['rendered_scale_xy'],[2,2])
            clean = frame['clean_sheet_box']
            masked = frame['mask_sheet_box']
            for x,y,selected in [(21+4*i,41,True),(121,71,False)]:
                a = pixels[clean[1]+2*y, clean[0]+2*x].astype(int)
                b = pixels[masked[1]+2*y, masked[0]+2*x].astype(int)
                if selected:
                    self.assertGreater(a[1]-b[1],35)
                else:
                    self.assertLess(np.abs(a-b).max(),15)

    def test_auto_crop_is_fixed_across_frames_and_does_not_follow_each_mask(self):
        metadata,_ = self.inspect()
        self.assertEqual(len({tuple(f['roi']) for f in metadata['frames']}),1)
        self.assertLessEqual(metadata['frames'][0]['roi'][0],20)
        self.assertGreaterEqual(metadata['frames'][0]['roi'][2],31)

    def test_missing_mask_is_explicit_and_not_interpolated(self):
        p=self.results/'frames/000001.json'
        data=json.loads(p.read_text())
        data['objects']=[data['objects'][1]]
        p.write_text(json.dumps(data))
        metadata,_=self.inspect()
        middle=metadata['frames'][1]
        self.assertFalse(middle['present'])
        self.assertEqual(middle['mask_pixels_in_crop'],0)
        self.assertIsNone(middle['mask_box_xyxy'])

    def test_reject_wrong_video_hash_and_wrong_timestamps(self):
        p=self.results/'manifest.json'
        p.write_text(json.dumps(self.manifest|dict(source_sha256='0'*64)))
        with self.assertRaisesRegex(ValueError,'source hash'):
            self.inspect()
        p.write_text(json.dumps(self.manifest))
        p=self.results/'frames/000001.json'
        data=json.loads(p.read_text());data['seconds']=99
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'timeline'):
            self.inspect()

    def test_reject_outside_artifacts_bad_roi_and_unknown_track(self):
        with self.assertRaises(ValueError):
            self.inspect(roi=[-1,0,50,50])
        with self.assertRaises(ValueError):
            self.inspect(zoom=float('nan'))
        with self.assertRaisesRegex(ValueError,'Unknown track'):
            inspect_track(self.inspector,'clip.mkv','tracks','wrong:1',[0,1])
        with tempfile.TemporaryDirectory() as outside:
            external=Path(outside)/'mask.npz'
            original=self.results/'masks/000000.npz'
            external.write_bytes(original.read_bytes())
            original.unlink();original.symlink_to(external)
            with self.assertRaisesRegex(ValueError,'workspace'):
                self.inspect()

    def test_point_completion_automatically_returns_seed_images_once(self):
        result = dict(request_id='test-request', status='complete', results_path='tracks',
                      verification_status='unverified', inspection_request=dict(
                          video_path='clip.mkv', results_path='tracks', track_id='target:3',
                          frame_indices=[0,1,2]))
        async def check():
            server = create_server(self.root)
            with patch.object(Sam3Jobs, 'status', return_value=result):
                content = await server.call_tool('sam3_status', {'request_id':'test-request'})
                self.assertEqual([b.type for b in content], ['text','image'])
                metadata = json.loads(content[0].text)
                self.assertEqual(metadata['seed_inspection']['verification_status'], 'unverified')
                again = await server.call_tool('sam3_status', {'request_id':'test-request'})
                self.assertEqual([b.type for b in again], ['text'])
            # A cached point result completing immediately on submit gets the same view.
            server = create_server(self.root)
            with patch.object(Sam3Jobs, 'submit', return_value=result):
                content = await server.call_tool('sam3_submit', {
                    'video_path':'clip.mkv', 'point_xy':[22,41], 'prompt_frame':0})
                self.assertEqual([b.type for b in content], ['text','image'])
        asyncio.run(check())

    def test_blocking_submit_and_status_return_completed_seed_images(self):
        pending=dict(request_id='waiting-request',status='queued')
        complete=dict(request_id='waiting-request',status='complete',results_path='tracks',
                      inspection_request=dict(video_path='clip.mkv',results_path='tracks',
                                              track_id='target:3',frame_indices=[0,1,2]))
        async def check():
            with patch.dict(os.environ,VR_SAM3_WAIT_SECONDS='60'):
                server=create_server(self.root)
            with patch.object(Sam3Jobs,'submit',return_value=pending), patch.object(Sam3Jobs,'wait_for_result',return_value=complete) as wait:
                content=await server.call_tool('sam3_submit',dict(video_path='clip.mkv',point_xy=[22,41]))
                wait.assert_called_once_with('waiting-request',60)
                self.assertEqual([b.type for b in content],['text','image'])
                self.assertEqual(json.loads(content[0].text)['status'],'complete')
                self.assertIn('inspection_id', json.loads(content[0].text)['seed_inspection'])
            with patch.object(Sam3Jobs,'status',return_value=pending), patch.object(Sam3Jobs,'wait_for_result',return_value=complete) as wait:
                content=await server.call_tool('sam3_status',dict(request_id='waiting-request'))
                wait.assert_called_once_with('waiting-request',60)
                self.assertEqual(json.loads(content[0].text)['status'],'complete')
        asyncio.run(check())

    def test_full_coverage_is_independent_of_sampling_and_seed_is_default(self):
        (self.results/'overlays').mkdir()
        for index in range(4):
            Image.open(self.root/f'{index:03d}.png').save(self.results/'overlays'/f'{index:06d}.jpg')
        manifest = self.manifest | dict(prompt_mode='point', prompt='target', prompts=['target'],
                                        seed=dict(frame_index=1, point_xy=[25,41]),
                                        coordinate_system='source pixels', identity_note='unverified')
        (self.results/'manifest.json').write_text(json.dumps(manifest))
        for index in [0,3]:
            path=self.results/'frames'/f'{index:06d}.json'
            record=json.loads(path.read_text())
            record['objects']=[o for o in record['objects'] if o['track_id']!='target:3']
            path.write_text(json.dumps(record))
        default,_=track_frames(self.root,'tracks',count=2)
        self.assertEqual(default['sampling_policy'],'seed_neighborhood')
        self.assertEqual(default['sampled_frame_indices'],[0,1])
        overview,_=track_frames(self.root,'tracks',count=2,sampling='overview')
        self.assertEqual(overview['sampled_frame_indices'],[0,3])
        self.assertTrue(all(all(o['track_id']!='target:3' for o in f['objects']) for f in overview['frames']))
        summary=next(t for t in overview['track_coverage'] if t['track_id']=='target:3')
        self.assertEqual(summary['reported_frame_count'],2)
        self.assertEqual(summary['presence_ranges'],[[1,2]])
        self.assertEqual(overview['track_coverage'],default['track_coverage'])
        explicit,_=track_frames(self.root,'tracks',frame_indices=[3])
        self.assertEqual(explicit['sampling_policy'],'explicit')

    def test_stdio_inspection_returns_metadata_and_image(self):
        async def check():
            params=StdioServerParameters(command=sys.executable,args=[
                str(Path(__file__).with_name('server.py')),'--workspace',str(self.root)])
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    initialized=await session.initialize()
                    self.assertIn('neither SAM3 nor D4RT is required',initialized.instructions)
                    self.assertIn('A failed text detection does not require a geometric retry',initialized.instructions)
                    result=await session.call_tool('sam3_inspect',dict(
                        video_path='clip.mkv',results_path='tracks',track_id='target:3',frame_indices=[0,1,2]))
                    self.assertFalse(result.isError,result)
                    self.assertEqual([b.type for b in result.content],['text','image'])
                    metadata=json.loads(result.content[0].text)
                    self.assertEqual(metadata['verification_status'],'unverified')
                    self.assertIn('inspection_id', metadata)
                    self.assertEqual(len(metadata['frames']),3)
        asyncio.run(check())


if __name__=='__main__':
    unittest.main()
