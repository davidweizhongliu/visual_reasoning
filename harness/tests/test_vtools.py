"""Unit tests that need no video and no ffmpeg (safe on any machine). Real-video checks: tests/smoke_remote.sh."""
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from vtools import cli, index, media, timeline  # noqa: E402


def test_parse_box_orders_corners_and_keeps_line_endpoints():
    info = dict(width=640, height=480)
    assert media.parse_box('100,200,10,20,cup', info)[:4] == (10, 20, 100, 200)
    assert media.parse_box('100,200,10,20,cup', info)[4] == 'cup'
    # a diagonal line must keep its endpoints
    assert media.parse_box('100,20,10,200,rope', info, line=True)[:4] == (100, 20, 10, 200)
    assert media.parse_box('-5,0,9999,10', info)[:4] == (0, 0, 639, 10)


def test_shift_recovers_translation():
    rng = np.random.default_rng(0)
    a = rng.random((64, 96)).astype(np.float32)
    b = np.roll(np.roll(a, 3, axis=0), -5, axis=1)
    assert timeline._shift(b, a) == (3, -5) or timeline._shift(a, b) == (3, -5)


def test_spikes_find_flash_and_cut():
    fps = 10
    sig = np.full(100, 1.0, np.float32)
    sig[30] = 20.0                                   # brief event (returns to the earlier picture)
    sig[70] = 60.0                                   # cut (picture stays changed)
    thumbs = [np.zeros((4, 4), np.uint8) for _ in range(100)]
    for k in range(70, 100):
        thumbs[k] = np.full((4, 4), 200, np.uint8)
    peaks, cuts, base, mad = timeline._spikes(sig, fps, 4, thumbs)
    assert 70 in cuts
    assert any(abs(p - 30) <= 1 for p in peaks)


def test_search_ranks_the_scene_with_the_names():
    idx = dict(segments=[
        dict(n=0, start=0, end=60, lines=[dict(start=1, text='Good morning, everyone.')], thumbnails=None),
        dict(n=1, start=60, end=120, lines=[dict(start=61, text='Penelope, I have to tell you the truth.'),
                                             dict(start=70, text='Bloom, it was all a con?')], thumbnails=None),
        dict(n=2, start=120, end=180, lines=[dict(start=121, text='The train leaves at noon.')], thumbnails=None),
    ])
    res = index.search(idx, 'Bloom confession to Penelope')
    assert res['results'][0]['segment'] == 1
    assert res['results'][0]['matching_lines']


def test_segments_snap_to_cuts_and_cover_the_video():
    segs = index.segments(400.0, [65.0, 130.0, 300.0])
    assert segs[0] == (0.0, 65.0)
    assert segs[-1][1] == 400.0
    assert all(b[0] == a[1] for a, b in zip(segs, segs[1:]))


def test_sheet_and_save():
    with tempfile.TemporaryDirectory() as d:
        media.OUT_DIR = d
        tiles = [Image.new('RGB', (64, 48), (k * 40, 0, 0)) for k in range(5)]
        img = media.sheet(tiles, [f'{k}s' for k in range(5)], 3, 'title', 64)
        p1, p2 = media.save(img, 'x.jpg'), media.save(img, 'x.jpg')
        assert os.path.exists(p1) and os.path.exists(p2) and p1 != p2


def test_cli_help_lists_commands():
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert cli.main(['--help']) == 0
    for c in ('frames', 'sweep', 'zoom', 'timeline', 'measure', 'depth', 'index'):
        assert f'vt {c}' in buf.getvalue()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
