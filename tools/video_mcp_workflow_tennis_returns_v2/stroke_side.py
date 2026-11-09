"""Stroke side for one shot (tennis_returns_v1, return_ledger): which side of the hitter's OWN body the stroke is
on, from a pose model, converted to forehand/backhand with the hitter's hand.

tennis_returns_v2: the measurement reports the contact time it was taken at (workflow_stroke_side may re-centre it
on the contact frame the observer reads) and hitter_check, whether the posed person is the measured hitter (the
only measured reason a stable reading may be set aside).

Frames around the shot's contact are posed with the RTMPose build used by pose_side.py (RTMDet-m + RTMPose-m
COCO-17, open-mmlab/mmpose, Apache-2.0); the hitter is the person nearest the measured hitter box, followed frame
to frame (pose_side.measure). From that track, analyse() measures, all in torso lengths (shoulder centre to hip
centre) so that player size and distance cancel:

  noise      the keypoint noise of this track: shoulder and hip x offsets from the torso centre change slowly, so
             their frame-to-frame second differences are noise; sigma = 1.4826 * median|d2| / sqrt(6) (the
             standard deviation of white noise, from the robust spread of its second difference), floored at half
             a source pixel. A reading is decisive only beyond BOUND_SIGMAS sigma.
  peak       the acting arm's wrist: the wrist moving fastest relative to the torso within the contact time's
             uncertainty (ball_hits.GAP, the tracker's clustering gap, plus one frame).
  side       the acting wrist's image side of the torso centre at the start of the forward swing
             (PREP_SECONDS before the speed peak, converted to frames with the video's frame rate; the racket is
             drawn back on the stroke side) - stable when every sample has the median's sign and the median is
             decisive. The side at the speed peak (about contact) is reported too.
  facing     two voting cues: keypoint left/right ordering (the model's LEFT shoulder and hip on image-right
             means the player faces the camera; decisive beyond the noise bound) and the court end (a player
             faces the net: the far player faces the camera). A tie goes to the court end. Face visibility (nose
             and eyes scored against the limbs) is reported but does not vote: in a first trial on broadcast
             footage the model scored face keypoints above the limbs for players with their backs to the camera.
  own side   the image side mirrored when facing the camera; with the hand, forehand (hand side) or backhand.
  body axis  a cross-check: the wrist's offset along the model's own left-to-right hip axis (no facing needed,
             but it relies on the model's left/right labels).

status: "stable" when the side is stable, the facing is decided and no voting cue disagrees, and the body-axis
check (when decisive) agrees; "uncertain" otherwise; "unavailable" when the hitter could not be posed.
Everything is a measurement for the observer to check in the frames.
"""
import math

import numpy as np

BOUND_SIGMAS = 2.0                    # a reading counts beyond this many noise standard deviations
PREP_SECONDS = (0.08, 0.16)           # start of the forward swing, before the wrist speed peak (as in pose_side)
LSH, RSH, LHIP, RHIP = 5, 6, 11, 12
FACE = (0, 1, 2)                      # nose, eyes
LIMBS = (7, 8, 9, 10, 13, 14, 15, 16)  # elbows, wrists, knees, ankles: visible from front and back alike
END_FACING = {'far': 'toward camera', 'near': 'away from camera'}
VOTING = ('keypoint_order', 'court_end')   # face_visibility is reported only (see facing above)


def _geom(person):
    k = np.asarray(person['keypoints'], float)
    torso = k[[LSH, RSH, LHIP, RHIP]].mean(0)
    length = float(np.linalg.norm(k[[LSH, RSH]].mean(0) - k[[LHIP, RHIP]].mean(0))) + 1e-6
    return k, torso, length


def own_side(image_side, facing):
    side = image_side.split('-')[1]
    if facing == 'toward camera':
        side = {'left': 'right', 'right': 'left'}[side]
    return 'own-' + side


def noise_sigma(track, source_px=1.0):
    """Keypoint noise of a track in torso lengths (see module docstring)."""
    rel, lengths = {}, []
    for n, p in enumerate(track):
        if p:
            k, torso, length = _geom(p)
            rel[n] = (k[[LSH, RSH, LHIP, RHIP], 0] - torso[0]) / length
            lengths.append(length)
    d2 = [np.abs(rel[n - 1] - 2 * rel[n] + rel[n + 1]) for n in rel if n - 1 in rel and n + 1 in rel]
    sigma = 1.4826 * float(np.median(np.concatenate(d2))) / math.sqrt(6) if d2 else 0.0
    floor = 0.5 * float(source_px) / float(np.median(lengths)) if lengths else 0.0
    return max(sigma, floor), dict(from_second_differences=round(sigma, 4), half_pixel_floor=round(floor, 4),
                                   samples=len(d2))


def analyse(track, times, contact_seconds, fps, source_px=1.0, court_end=None, hand=None, search_seconds=None):
    """track: per frame the hitter's pose (keypoints, keypoint_scores) or None; times: their seconds.
    Returns (result dict, (peak index, wrist) or None)."""
    tracked = [n for n, p in enumerate(track) if p]
    if len(tracked) < 5:
        return dict(status='unavailable', reason=f'the hitter was posed in only {len(tracked)} of {len(track)} frames'), None
    sigma, noise = noise_sigma(track, source_px)
    bound = BOUND_SIGMAS * sigma
    if search_seconds is None:
        from ball_hits import GAP
        search_seconds = GAP + 1.0 / fps
    speed = {}
    for n in range(1, len(track) - 1):
        a, b, c = track[n - 1], track[n], track[n + 1]
        if not (a and b and c):
            continue
        ka, ta, _ = _geom(a); kc, tc, _ = _geom(c); _, _, length = _geom(b)
        speed[n] = max((float(np.linalg.norm((kc[w] - tc) - (ka[w] - ta))) / 2 / length, w) for w in (9, 10))
    window = [n for n in speed if abs(times[n] - contact_seconds) <= search_seconds]
    if not window:
        return dict(status='unavailable', reason='the hitter was not posed through the contact',
                    tracked_frames=len(tracked), frames=len(track)), None
    peak = max(window, key=lambda n: speed[n][0])
    wrist = speed[peak][1]

    def offset(n):
        if not (0 <= n < len(track)) or track[n] is None:
            return None
        k, torso, length = _geom(track[n])
        return round(float((k[wrist][0] - torso[0]) / length), 3)

    def axis_offset(n):
        if not (0 <= n < len(track)) or track[n] is None:
            return None
        k, torso, length = _geom(track[n])
        axis = k[RHIP] - k[LHIP]
        if np.linalg.norm(axis) / length <= bound:
            return None  # hips seen edge-on: no axis
        return round(float(np.dot(k[wrist] - torso, axis / np.linalg.norm(axis)) / length), 3)

    lo, hi = max(1, round(PREP_SECONDS[0] * fps)), max(2, round(PREP_SECONDS[1] * fps))
    prep_frames = list(range(peak - hi, peak - lo + 1))
    prep = [offset(n) for n in prep_frames]
    vals = [v for v in prep if v is not None]
    median = float(np.median(vals)) if vals else None
    side_stable = (len(vals) >= 2 and abs(median) > bound and all(np.sign(v) == np.sign(median) for v in vals))
    side = None if median is None or abs(median) <= bound else ('image-right' if median > 0 else 'image-left')
    at_peak = offset(peak)

    # Facing cues.
    cues = {}
    order = []
    for n in tracked:
        k, _, length = _geom(track[n])
        order.append(((k[LSH, 0] - k[RSH, 0]) + (k[LHIP, 0] - k[RHIP, 0])) / 2 / length)
    order_median = float(np.median(order))
    cues['keypoint_order'] = dict(left_minus_right_torso_lengths=round(order_median, 3),
                                  facing=None if abs(order_median) <= bound else
                                  ('toward camera' if order_median > 0 else 'away from camera'))
    face, limbs = [], []
    for n in tracked:
        s = np.asarray(track[n].get('keypoint_scores') or [], float)
        if len(s) >= 17:
            face.append(float(s[list(FACE)].mean()))
            limbs.extend(float(s[i]) for i in LIMBS)
    if face and limbs:
        f, mid, low = float(np.median(face)), float(np.median(limbs)), float(np.percentile(limbs, 25))
        cues['face_visibility'] = dict(face_score=round(f, 3), limb_median=round(mid, 3), limb_lower_quartile=round(low, 3),
                                       facing='toward camera' if f >= mid else 'away from camera' if f < low else None)
    if court_end in END_FACING:
        cues['court_end'] = dict(end=court_end, facing=END_FACING[court_end])
    votes = [c['facing'] for name, c in cues.items() if c.get('facing') and name in VOTING]
    toward, away = votes.count('toward camera'), votes.count('away from camera')
    if toward != away:
        facing = 'toward camera' if toward > away else 'away from camera'
    else:
        facing = (cues.get('court_end') or {}).get('facing')
    agree = votes.count(facing) if facing else 0
    against = len(votes) - agree
    facing_consistent = facing is not None and agree >= 1 and against == 0

    own = own_side(side, facing) if side and facing else None
    axis_vals = [v for v in (axis_offset(n) for n in prep_frames) if v is not None]
    axis_median = float(np.median(axis_vals)) if axis_vals else None
    axis_own = None if axis_median is None or abs(axis_median) <= bound else ('own-right' if axis_median > 0 else 'own-left')
    axis_agrees = axis_own is None or own is None or axis_own == own
    status = 'stable' if side_stable and facing_consistent and own and axis_agrees else 'uncertain'
    result = dict(
        status=status, side=side, facing=facing, own_side=own,
        label=None if not own or hand not in ('right', 'left') else ('forehand' if own == 'own-' + hand else 'backhand'),
        side_detail=dict(prep_offsets_torso_lengths=prep, prep_median=None if median is None else round(median, 3),
                         stable=bool(side_stable), peak_seconds=round(times[peak], 3), peak_offset_torso_lengths=at_peak,
                         peak_side=None if at_peak is None or abs(at_peak) <= bound else
                         ('image-right' if at_peak > 0 else 'image-left'),
                         wrist='right (model label)' if wrist == 10 else 'left (model label)'),
        facing_detail=dict(cues=cues, agree=agree, against=against, consistent=bool(facing_consistent)),
        body_axis=dict(median_torso_lengths=None if axis_median is None else round(axis_median, 3), own_side=axis_own,
                       agrees=bool(axis_agrees)),
        bound=dict(torso_lengths=round(bound, 4), sigmas=BOUND_SIGMAS, noise=noise, prep_frames_before_peak=[lo, hi],
                   fps=round(fps, 3)),
        note=('Side of the acting wrist relative to the torso centre in the image at the start of the forward swing, '
              'which way the player faces (voting cues: keypoint left/right order and court end; face visibility is '
              'reported only), and the resulting own side and stroke for his hand. "uncertain": the samples or cues disagree or sit within '
              'the measured keypoint noise - decide from the frames.'))
    return result, (peak, wrist)


def hitter_check(track, pick, crop, scale, hitter_box):
    """tennis_returns_v2: is the posed person the measured hitter? The posed person's box at the wrist speed peak
    (from its keypoints, in source pixels) against the hitter's box from the ball tracker: centre distance in hitter
    heights; mismatch beyond HITTER_MISMATCH."""
    if not hitter_box or not pick or track[pick[0]] is None:
        return None
    k = np.asarray(track[pick[0]]['keypoints'], float)
    scores = np.asarray(track[pick[0]].get('keypoint_scores') or [], float)
    if len(scores) == len(k) and (scores >= 0.3).sum() >= 4:
        k = k[scores >= 0.3]
    xs, ys = crop[0] + k[:, 0] / scale, crop[1] + k[:, 1] / scale
    posed = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    hx0, hy0, hx1, hy1 = [float(v) for v in hitter_box]
    height = max(hy1 - hy0, 1.0)
    distance = float(np.hypot((posed[0] + posed[2]) / 2 - (hx0 + hx1) / 2, (posed[1] + posed[3]) / 2 - (hy0 + hy1) / 2))
    return dict(posed_box=[round(v, 1) for v in posed], hitter_box=[round(v, 1) for v in (hx0, hy0, hx1, hy1)],
                distance_hitter_heights=round(distance / height, 2), mismatch=bool(distance / height > HITTER_MISMATCH))


HITTER_MISMATCH = 0.5     # posed-person centre this many hitter heights from the measured hitter: another person


def measure(inspector, video_path, contact_seconds, subject_xy, box=None, court_end=None, hand=None, timeout=600,
            hitter_box=None):
    """Pose the hitter around the contact and analyse it. Returns (result, frames, crop, indices, track, pick).
    hitter_box (the ball tracker's hitter box at the contact) adds hitter_check; contact_seconds is reported."""
    import pose_side
    video = inspector._load(video_path)
    fps = len(video['elapsed']) / max(video['duration_seconds'], 1e-6)
    _, frames, crop, indices, track, _ = pose_side.measure(inspector, video_path, contact_seconds, subject_xy, box,
                                                           timeout)
    scale = pose_side.UPSCALE_TO / (crop[3] - crop[1])
    times = [video['elapsed'][i] for i in indices]
    result, pick = analyse(track, times, float(contact_seconds), fps, scale, court_end, hand)
    result['contact_seconds'] = round(float(contact_seconds), 3)
    check = hitter_check(track, pick, crop, scale, hitter_box)
    if check is not None:
        result['hitter_check'] = check
    return result, frames, crop, indices, track, pick
