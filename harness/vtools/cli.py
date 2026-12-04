"""vt: video inspection commands. Each prints JSON and writes images under ./vt_out/ (open the images to look).

  vt info VIDEO
  vt frames VIDEO --start S --end E [--fps F | --n N] [--roi x0,y0,x1,y1] [--tile W]
        frames of a window as labelled sheets (24 per sheet, at most 120 frames per call); --roi crops to a region
  vt frames VIDEO --start S --end E --guided "text" [--n N]
        N frames placed by a text match: denser where it matches (SigLIP 2), with 30% spread evenly over the window
  vt find VIDEO "text" ["another text" ...] [--start S --end E] [--top K]
        search the whole clip by description: match score over time (curve image) and the best-matching moments as
        thumbnails with windows to inspect. Scores point to where to look; confirm with vt frames / vt zoom
  vt objects VIDEO "<what>" ["<other thing>" ...] --at T [--ref "<what>"|ID]
        every instance of up to 4 described things on one frame, numbered: box, size, ground-contact row, and depth
        measured over each object's own mask on ONE depth map, with a nearest-to-farthest table relative to the
        reference (default: the first thing found), and a METRIC 3D table (MoGe-3): how many metres each object is
        left/right of and in front of/behind the reference, the closest ground gap between them, and heights in
        metres; plus a depth image and a top-down map. Use it to check WHICH thing the question means and how far
        apart things really are (reach, fit, what something would hit)
  vt objects VIDEO "<what>" --start S --end E [--fps F]
        track every instance through a window: when each is visible, how it moves with camera pans removed, how its
        box height changes (approach, crouch, bend) and how it tilts (sway, tipping); overlays, crops, motion plot
  vt motionmap VIDEO [--start S --end E]
        where in the frame things move (camera motion removed): a heat map and the most active regions, how much of
        the time each moves and its rhythm. For "does anything move / sway / flicker" questions, before deciding
        nothing moves
  vt body VIDEO "<who>" --start S --end E [--fps F] [--who-at x,y]
        enlarged close-ups of one person's head, hands and feet on every sampled frame (default 6/s, at most 96
        frames), one row per part: what the head hits, what the hands hold or turn, where the feet land. "not
        found" = the pose model missed that part on that frame, not that it is absent
  vt support VIDEO "<thing>" --start S --end E [--thing-at x,y]
        what touches a thing and where along it over a window (wheels, legs, stands, chains, ropes, hooks, hands,
        people), and how much of its lower edge is hidden. For would-it-tip / what-holds-it-up questions
  vt motion VIDEO "<who>" --start S --end E [--who-at x,y]
        HOW one followed thing moves over a few seconds (at most 72 frames, 15 a second), measured: sudden moves or a
        steady pace, the body stretching out and folding back (springing, lunging), posture. Frames show poses;
        this states the movement
  vt handling VIDEO "<thing>" [--start S --end E] [--who "<person>"] [--closeups]
        when people's hands are on a thing over a window (default the whole clip, 2 frames a second), as time
        segments with hand close-ups: finds the moments someone works on, holds, turns or places it
  vt replays VIDEO
        later shots that re-show an earlier moment (replays, slow motion, recaps): which span re-shows which, and at
        what speed (0.25 = four times slower), with side-by-side strips. Use it to tell a replay from a new event
  vt contact VIDEO "<A>" "<B>" --start S --end E [--a-at x,y] [--b-at x,y]
        when two things touch over time: a timeline of when their outlines meet or are apart (with the 3D depth
        gap at the meeting point), and crops of the contact region. For holding, supporting, touching questions
  vt reach VIDEO "<who>" "<target>" --start S --end E   over a window: the highest this figure's limbs actually get
        versus the target's top, in units of the figure's own height (scale-free: use this for cartoons and toys)
  vt reach VIDEO "<who>" "<target>" --at T [--who-at x,y] [--target-at x,y]
        in metres at that moment: how high each person's hands are above the ground and how far from the target,
        versus the target's top surface ("the hand is 0.18 m below the top"). For can-reach / can-place questions
  vt sightline VIDEO "<who>" "<target>" --at T [--who-at x,y] [--target-at x,y]
        the 3D line from the person's eyes to the target and any visible surface on it ("blocked at 4.1 m"). For
        what-can-they-see questions; what the camera sees is not what they see
  vt origins VIDEO "<thing>" --start S --end E [--with "person"]
        where every instance of a thing first appears: already there, entering from an edge, or appearing inside
        the frame (carried in, uncovered), with crops at that moment and what it touched. For "what if X were
        absent" and "where did it come from" questions
  vt passes VIDEO "<who>" --region x0,y0,x1,y1 --start S --end E
        who enters or leaves a region (a door, a zone) and when, and who is heading toward it at the end. For
        "who goes next", order and counting questions
  vt camera VIDEO [--roi x0,y0,x1,y1]
        how the camera moves over the whole clip: when it is still, pans left/right or tilts, by about how many
        degrees, and the net turn per shot (cuts reset it). Use it before judging left/right, ahead/behind or
        direction of travel
  vt read VIDEO --start S --end E [--what "<thing with text>" | --roi x0,y0,x1,y1] [--fps F]
        what text and numbers say over time (signs, counters, scoreboards, captions): each region enlarged and read,
        a timeline of when each reading changes, and changes that do not fit counting. --what follows that thing
        as the camera moves; without it every text region is read. Strips of the crops come with it
  vt sweep VIDEO [--every S] [--tile W]
        the whole clip at legible size, one frame every S seconds, paged: an overview to find where to look
  vt zoom VIDEO --box x0,y0,x1,y1[,label] --start S --end E [--fps F]
  vt zoom VIDEO --follow "<thing>" --start S --end E [--fps F] [--margin M]   (the crop follows the thing as it or
        the camera moves; to see contact, follow the thing that is hit, e.g. "basketball hoop" --margin 1.5)
        one fixed region over a span, enlarged (small, distant or thin things)
  vt timeline VIDEO --start S --end E [--roi x0,y0,x1,y1] [--top K]
        change measured on EVERY frame of a window (camera shift removed): ranked spikes with every-frame strips,
        cuts and busiest seconds. For brief or repeated events that spaced samples miss (counting, "when does ...").
  vt measure VIDEO --at T --line x0,y0,x1,y1,label [--line ...]
        lengths of lines you draw on one frame and their ratio (size, width, fit); flags lines at different depths
        when the depth extra is installed
  vt depth VIDEO --at T [--box x0,y0,x1,y1,label ...] [--point x,y,label ...]   (for objects prefer vt objects:
        it measures on each object's mask; a box around a thin object includes background)
        which things are nearer or farther from the camera at one moment (relative, not metres)
  vt index build|search|scene|transcript|overview VIDEO [...]
        long videos: a transcript (Whisper) and scene index. search "names or words" ranks segments by what is said;
        scene N shows a segment's transcript and thumbnails; transcript S E prints the lines between two times;
        overview lists every segment. Then look at the frames of the window you found.

Coordinates are source pixels (vt info gives the size). Times are seconds from the start of the file.
The tools report what is in the frames or the audio; deciding what it means is up to you.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from . import index, looks, measure, media, timeline


WAIT_S = float(os.environ.get("VT_WAIT_S", 45))
RESTART_WAIT_S = 240                 # a GPU server restarting (models reload) is waited for, not bypassed   # the agent shell backgrounds commands past 60 s; answer before that


def _remote():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'agent_remote'))
    import remote
    return remote


def _forward_cpu(argv):
    """A non-GPU command on the vt server when it is a SLURM job's (its /health says serve_all) and every file the
    command names is inside the working folder: waits for the result (as running it here would), and returns its exit
    code. None = run it here, exactly as without SLURM."""
    remote = _remote()
    if not remote.serve_all():
        return None
    cwd = os.getcwd()
    out = os.environ.get('VT_OUT')
    if remote.files_problem(argv[1:], cwd) or (out and os.path.isabs(out) and not remote.inside(out, cwd)):
        return None
    try:
        res = remote.call(argv)
    except remote.Refused:
        return None
    sys.stdout.write(res.get('stdout', ''))
    sys.stdout.flush()
    sys.stderr.write(res.get('stderr', ''))
    if (res.get('code') or 0) < 0:
        remote.die_like(res['code'])         # killed there by a signal (forwarded from here): die of it here too
    return res.get('code', 1)


def _forward(argv):
    """Run a GPU command on the vt server (the agent's shell has no GPU). If it is still running after WAIT_S, say
    so: the server keeps working and the same command, run again, returns the result."""
    body = json.dumps(dict(argv=argv, cwd=os.getcwd(), vt_out=os.environ.get('VT_OUT'), wait=WAIT_S)).encode()
    req = urllib.request.Request(os.environ['VT_SERVER'].rstrip('/') + '/run', data=body,
                                 headers={'Content-Type': 'application/json'})
    deadline, res = time.time() + RESTART_WAIT_S, None
    while res is None:
        try:
            with urllib.request.urlopen(req, timeout=WAIT_S + 30) as r:
                res = json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 503 and time.time() < deadline:      # the server is restarting: wait for the fresh one
                time.sleep(5)
                continue
            try:
                msg = json.load(e).get('error')
            except Exception:
                msg = str(e)
            print(f'vt: {msg}', file=sys.stderr)
            return 2
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if time.time() < deadline:                        # refused while the server restarts: retry
                time.sleep(5)
                continue
            break
    if res is None:
        print(f'vt: GPU server unreachable for {RESTART_WAIT_S} s; running here on the CPU, which can take minutes',
              file=sys.stderr)
        os.environ['VT_IN_SERVER'] = '1'
        return main(argv)
    if not res.get('done'):
        print(json.dumps(dict(status='STILL RUNNING', running_s=res.get('running_s'),
                              next_step='Run exactly the same command again now: it waits for this result and '
                                        'returns it (do not answer before reading it).'), indent=1))
        return 3
    from . import observe
    if observe.CONVERT and res['code'] == 0:      # overlay observation format: convert the server's JSON here
        try:
            res['stdout'] = json.dumps(observe.to_overlay(json.loads(res['stdout']), media.CONTEXT), indent=1,
                                       ensure_ascii=False) + '\n'
        except ValueError:
            pass
    sys.stdout.write(res['stdout'])
    sys.stderr.write(res['stderr'])
    return res['code']


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(__doc__)
        return 0
    cmd = argv[0]
    media.CONTEXT = dict(cmd=cmd, video=argv[1] if len(argv) > 1 else None)
    if os.environ.get('VT_SERVER') and not os.environ.get('VT_IN_SERVER'):
        from . import server
        if server.needs_gpu(argv):
            return _forward(argv)
        code = _forward_cpu(argv)          # --slurm: the other commands run in the job too, when they can
        if code is not None:
            return code
    if cmd == 'vm':                       # tool-menu ablation: the models behind vt, run directly
        from . import vm
        return vm.main(argv[1:]) or 0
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
        p.add_argument('--guided', help='text: place the frames where this matches best (with an even share)')
        a = p.parse_args(argv[1:])
        if a.guided:
            from . import search
            media.emit(search.guided_frames(a.video, a.guided, a.start, a.end, a.n or 24, tile=a.tile))
        else:
            media.emit(looks.frames(a.video, a.start, a.end, a.fps, a.n, a.roi, a.tile))
    elif cmd == 'sweep':
        p.add_argument('--every', type=float)
        p.add_argument('--tile', type=int, default=360)
        a = p.parse_args(argv[1:])
        media.emit(looks.sweep(a.video, a.every, a.tile))
    elif cmd == 'zoom':
        p.add_argument('--box')
        p.add_argument('--follow', help='a thing to keep in the crop on every frame ("player in white 23", "ball")')
        p.add_argument('--margin', type=float, default=0.25, help='with --follow: space around the thing, in its sizes '
                       '(1.5 shows what is around a small thing such as a rim)')
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float, default=4.0)
        a = p.parse_args(argv[1:])
        if a.follow:
            media.emit(looks.zoom_follow(a.video, a.follow, a.start, a.end, a.fps, margin=a.margin))
        elif a.box:
            media.emit(looks.zoom(a.video, a.box, a.start, a.end, a.fps))
        else:
            raise SystemExit('give --box x0,y0,x1,y1 or --follow "<thing>"')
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
    elif cmd == 'objects':
        p.add_argument('text', nargs='+', help='what to find, in a few words ("person", "white tent", "log"); with '
                       '--at, up to 4 descriptions measured on the same frame')
        p.add_argument('--ref', help='with --at: the description or id to compare depths against (default: the first)')
        p.add_argument('--at', type=float)
        p.add_argument('--start', type=float)
        p.add_argument('--end', type=float)
        p.add_argument('--fps', type=float)
        p.add_argument('--threshold', type=float, default=0.4)
        a = p.parse_args(argv[1:])
        from . import objects
        if a.at is not None:
            media.emit(objects.at_frame(a.video, a.text, a.at, a.threshold, a.ref))
        elif a.start is not None and a.end is not None:
            if len(a.text) > 1:
                raise SystemExit('Tracking takes one description')
            media.emit(objects.track(a.video, a.text[0], a.start, a.end, a.fps, a.threshold))
        else:
            raise SystemExit('Give --at T (one frame) or --start S --end E (track through a window)')
    elif cmd == 'body':
        p.add_argument('who', help='the person ("player in white", "man in blue shirt")')
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float)
        p.add_argument('--who-at', help='x,y source pixel on the person you mean (first frame)')
        a = p.parse_args(argv[1:])
        from . import body
        media.emit(body.body(a.video, a.who, a.start, a.end, a.fps, a.who_at))
    elif cmd == 'support':
        p.add_argument('thing', help='the thing whose support you ask about ("log", "bull float", "ladder")')
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float)
        p.add_argument('--thing-at', help='x,y source pixel on the one you mean (first frame)')
        a = p.parse_args(argv[1:])
        from . import support
        media.emit(support.support(a.video, a.thing, a.start, a.end, a.fps, a.thing_at))
    elif cmd == 'motion':
        p.add_argument('who', help='the thing to follow ("woman in blue vest", "dog", "ball")')
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float)
        p.add_argument('--who-at', help='x,y source pixel on the one you mean (first frame)')
        a = p.parse_args(argv[1:])
        from . import motion
        media.emit(motion.motion(a.video, a.who, a.start, a.end, a.fps, a.who_at))
    elif cmd == 'handling':
        p.add_argument('thing')
        p.add_argument('--start', type=float, default=0.0)
        p.add_argument('--end', type=float)
        p.add_argument('--fps', type=float, default=2.0)
        p.add_argument('--who', default='person')
        p.add_argument('--closeups', action='store_true', help='also every frame (15/s) of the hands, close up, '
                                                                'around each hands-on segment')
        a = p.parse_args(argv[1:])
        from . import handling
        end = a.end if a.end is not None else media.probe(a.video)['duration']
        media.emit(handling.handling(a.video, a.thing, a.start, end, a.fps, a.who, closeups=a.closeups))
    elif cmd == 'replays':
        a = p.parse_args(argv[1:])
        from . import replays
        media.emit(replays.replays(a.video))
    elif cmd == 'motionmap':
        p.add_argument('--start', type=float, default=0.0)
        p.add_argument('--end', type=float)
        p.add_argument('--fps', type=float)
        a = p.parse_args(argv[1:])
        from . import motionmap
        media.emit(motionmap.motionmap(a.video, a.start, a.end, a.fps))
    elif cmd == 'contact':
        p.add_argument('a', help='first thing ("hand", "person", "foot")')
        p.add_argument('b', help='second thing ("log", "ball", "door handle")')
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float)
        p.add_argument('--a-at', help='x,y source pixel on the A you mean (first frame)')
        p.add_argument('--b-at', help='x,y source pixel on the B you mean (first frame)')
        a = p.parse_args(argv[1:])
        from . import contact
        media.emit(contact.contact(a.video, a.a, a.b, a.start, a.end, a.fps, a.a_at, a.b_at))
    elif cmd in ('reach', 'sightline'):
        p.add_argument('who', help='the person or character ("pink elephant", "referee", "woman on the escalator")')
        p.add_argument('target', help='the thing to reach or see ("yellow block", "ball", "grey-haired woman")')
        p.add_argument('--at', type=float)
        p.add_argument('--start', type=float, help='reach only: with --end, the highest the limbs get over a window')
        p.add_argument('--end', type=float)
        p.add_argument('--threshold', type=float, default=0.4)
        p.add_argument('--who-at', help='x,y source pixel on the person you mean (when several match)')
        p.add_argument('--target-at', help='x,y source pixel on the target you mean')
        a = p.parse_args(argv[1:])
        from . import spatial
        if cmd == 'reach' and a.start is not None and a.end is not None:
            media.emit(spatial.reach_span(a.video, a.who, a.target, a.start, a.end, threshold=a.threshold,
                                          who_at=a.who_at, target_at=a.target_at))
            return 0
        if a.at is None:
            raise SystemExit('give --at T' + (' (or --start S --end E)' if cmd == 'reach' else ''))
        fn = spatial.reach if cmd == 'reach' else spatial.sightline
        media.emit(fn(a.video, a.who, a.target, a.at, a.threshold, who_at=a.who_at, target_at=a.target_at))
    elif cmd in ('origins', 'passes'):
        p.add_argument('text', help='what to follow ("ball", "person", "red car")')
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float)
        p.add_argument('--threshold', type=float, default=0.4)
        if cmd == 'origins':
            p.add_argument('--with', dest='with_text', help='also check what each instance touches when first seen '
                                                            '("person", "hand")')
            p.add_argument('--no-cap', action='store_true', help=argparse.SUPPRESS)   # the runner's overview only
        else:
            p.add_argument('--region', required=True, help='x0,y0,x1,y1[,label]: the door, zone or line to watch')
        a = p.parse_args(argv[1:])
        from . import instances
        if cmd == 'origins':
            media.emit(instances.origins(a.video, a.text, a.start, a.end, a.fps, a.with_text, a.threshold, cap=not a.no_cap))
        else:
            media.emit(instances.passes(a.video, a.text, a.region, a.start, a.end, a.fps, a.threshold))
    elif cmd == 'camera':
        p.add_argument('--fps', type=float)
        p.add_argument('--roi', help='measure on this box only (a stable part of the scene)')
        a = p.parse_args(argv[1:])
        from . import camera
        media.emit(camera.motion(a.video, a.fps, a.roi))
    elif cmd == 'read':
        p.add_argument('--start', type=float, required=True)
        p.add_argument('--end', type=float, required=True)
        p.add_argument('--what', help='what to read, e.g. "countdown display", "street sign", "scoreboard"')
        p.add_argument('--roi', help='a fixed box x0,y0,x1,y1 to read instead')
        p.add_argument('--fps', type=float)
        a = p.parse_args(argv[1:])
        from . import read
        media.emit(read.read(a.video, a.start, a.end, a.what, a.roi, a.fps))
    elif cmd == 'find':
        p.add_argument('query', nargs='+', help='1..4 text descriptions of what to find')
        p.add_argument('--start', type=float)
        p.add_argument('--end', type=float)
        p.add_argument('--top', type=int, default=8)
        p.add_argument('--gap', type=float)
        a = p.parse_args(argv[1:])
        from . import search
        media.emit(search.find(a.video, a.query, a.start, a.end, a.top, a.gap))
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
