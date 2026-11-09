"""vt: video inspection commands. Each prints JSON and writes images under ./vt_out/ (open the images to look).

  vt info VIDEO
  vt frames VIDEO --start S --end E [--fps F | --n N] [--roi x0,y0,x1,y1] [--tile W]
        frames of a window as labelled sheets (24 per sheet, at most 120 frames per call); --roi crops to a region
  vt sweep VIDEO [--every S] [--tile W]
        the whole clip at legible size, one frame every S seconds, paged: an overview to find where to look
  vt zoom VIDEO --box x0,y0,x1,y1[,label] --start S --end E [--fps F]
        one fixed region over a span, enlarged (small, distant or thin things)
  vt timeline VIDEO --start S --end E [--roi x0,y0,x1,y1] [--top K]
        change measured on EVERY frame of a window (camera shift removed): ranked spikes with every-frame strips,
        cuts and busiest seconds. For brief or repeated events that spaced samples miss (counting, "when does ...").
  vt measure VIDEO --at T --line x0,y0,x1,y1,label [--line ...]
        lengths of lines you draw on one frame and their ratio (size, width, fit); flags lines at different depths
        when the depth extra is installed
  vt depth VIDEO --at T [--box x0,y0,x1,y1,label ...] [--point x,y,label ...]
        which things are nearer or farther from the camera at one moment (relative, not metres)
  vt index build|search|scene|transcript|overview VIDEO [...]
        long videos: a transcript (Whisper) and scene index. search "names or words" ranks segments by what is said;
        scene N shows a segment's transcript and thumbnails; transcript S E prints the lines between two times;
        overview lists every segment. Then look at the frames of the window you found.

Coordinates are source pixels (vt info gives the size). Times are seconds from the start of the file.
The tools report what is in the frames or the audio; deciding what it means is up to you.
"""
import argparse
import sys

from . import index, looks, measure, media, timeline


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(__doc__)
        return 0
    cmd = argv[0]
    if cmd == 'index':
        return index.main(['vt index'] + argv[1:]) or 0
    p = argparse.ArgumentParser(prog=f'vt {cmd}', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('video')
    if cmd == 'info':
        a = p.parse_args(argv[1:])
        media.emit(dict(command='info', **media.probe(a.video)))
    elif cmd == 'frames':
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float)
        p.add_argument('--n', type=int)
        p.add_argument('--roi')
        p.add_argument('--tile', type=int)
        a = p.parse_args(argv[1:])
        media.emit(looks.frames(a.video, a.start, a.end, a.fps, a.n, a.roi, a.tile))
    elif cmd == 'sweep':
        p.add_argument('--every', type=float)
        p.add_argument('--tile', type=int, default=360)
        a = p.parse_args(argv[1:])
        media.emit(looks.sweep(a.video, a.every, a.tile))
    elif cmd == 'zoom':
        p.add_argument('--box', required=True)
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float, default=4.0)
        a = p.parse_args(argv[1:])
        media.emit(looks.zoom(a.video, a.box, a.start, a.end, a.fps))
    elif cmd == 'timeline':
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--roi')
        p.add_argument('--top', type=int, default=4)
        a = p.parse_args(argv[1:])
        media.emit(timeline.timeline(a.video, a.start, a.end, a.roi, a.top))
    elif cmd == 'measure':
        p.add_argument('--at', type=float, required=True)
        p.add_argument('--line', action='append', required=True)
        a = p.parse_args(argv[1:])
        media.emit(measure.measure(a.video, a.at, a.line))
    elif cmd == 'depth':
        p.add_argument('--at', type=float, required=True)
        p.add_argument('--box', action='append', default=[])
        p.add_argument('--point', action='append', default=[])
        a = p.parse_args(argv[1:])
        media.emit(measure.depth(a.video, a.at, a.box, a.point))
    else:
        print(f'Unknown command {cmd!r}.\n' + __doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
