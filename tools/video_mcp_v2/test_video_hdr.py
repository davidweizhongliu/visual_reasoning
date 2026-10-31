"""HDR sources: frames are decoded from a tone-mapped proxy with the same frames; SDR is untouched."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from video import VideoInspector


def write_clip(path, hdr):
    tags = (['-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67', '-colorspace', 'bt2020nc', '-pix_fmt',
             'yuv420p10le'] if hdr else ['-pix_fmt', 'yuv420p'])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=10:duration=2',
                    '-c:v', 'libx264', *tags, str(path)], check=True)


class HdrProxyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_clip(self.root / 'hdr.mp4', True)
        write_clip(self.root / 'sdr.mp4', False)
        self.inspector = VideoInspector(self.root, timeout=120)

    def tearDown(self):
        self.tmp.cleanup()

    def test_hdr_frames_come_from_a_same_length_sdr_proxy(self):
        video = self.inspector._load('hdr.mp4')
        proxy = Path(video['decode_path'])
        self.assertNotEqual(proxy, Path(video['path']))
        self.assertEqual(proxy.parent.name, '.video_sdr')
        self.assertIn('tone-mapped', video['dynamic_range'])
        counted = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries', 'stream=nb_read_frames,'
                                  'color_transfer', '-of', 'csv=p=0', str(proxy)], capture_output=True, text=True,
                                 check=True).stdout.strip()
        self.assertIn(str(video['frame_count']), counted)
        self.assertNotIn('arib-std-b67', counted)
        pages = self.inspector.inspect_frames('hdr.mp4', mode='sequence', start_seconds=0, count=4)
        self.assertTrue(pages[0][1].startswith(b'\xff\xd8'))
        self.assertEqual(Path(self.inspector._load('hdr.mp4')['decode_path']), proxy)  # cached, not rebuilt

    def test_sdr_is_decoded_from_the_original(self):
        video = self.inspector._load('sdr.mp4')
        self.assertEqual(video['decode_path'], video['path'])
        self.assertNotIn('dynamic_range', video)


if __name__ == '__main__':
    unittest.main()
