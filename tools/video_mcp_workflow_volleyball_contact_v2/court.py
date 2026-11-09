"""A tennis court in the image, from its four outer corners (tennis_bounce_v1, bounce_ledger).

The agent marks the corners of the outer (doubles) court lines; a homography maps image points to court metres
(x across from the image-left doubles sideline, y along from the far baseline), so any bounce point can be placed
in a zone, and the court's lines can be drawn back on a frame to check the fit.
Zones follow singles play: inside the singles court a bounce is in the left or right service box (between a
service line and the net) or the backcourt (between a service line and a baseline); anywhere else is out.
Left and right are from the perspective of the player on that side: the near player faces away from the camera
(their left is image-left), the far player faces it (their left is image-right).
"""
import numpy as np

LENGTH = 23.77            # baseline to baseline
DOUBLES = 10.97           # doubles sideline to sideline
ALLEY = 1.37              # doubles alley width: singles sidelines at ALLEY and DOUBLES - ALLEY
NET = LENGTH / 2
SERVICE = 6.40            # service line to net
CENTRE = DOUBLES / 2
COURT_CORNERS = np.float32([[0, 0], [DOUBLES, 0], [DOUBLES, LENGTH], [0, LENGTH]])


def fit(corners):
    """corners: image points [far-left, far-right, near-right, near-left] (image left/right) of the outer lines.
    Returns the 3x3 homography image -> court metres."""
    import cv2
    points = np.float32(corners)
    if points.shape != (4, 2):
        raise ValueError('corners: four [x, y] image points: far-left, far-right, near-right, near-left')
    return cv2.getPerspectiveTransform(points, COURT_CORNERS)


def to_court(homography, xy):
    x, y, w = np.asarray(homography, float) @ np.array([xy[0], xy[1], 1.0])
    return float(x / w), float(y / w)


def to_image(homography, court_xy):
    x, y, w = np.linalg.inv(np.asarray(homography, float)) @ np.array([court_xy[0], court_xy[1], 1.0])
    return float(x / w), float(y / w)


BALL_RADIUS = 0.033       # metres: a ball touching the line is in, so its centre may lie this far beyond the edge


def _inside(cx, cy, allowance=0.0):
    return (ALLEY - allowance <= cx <= DOUBLES - ALLEY + allowance) and (-allowance <= cy <= LENGTH + allowance)


def _name(cx, cy, side):
    if not _inside(cx, cy, BALL_RADIUS):
        return 'out'
    if abs(cy - NET) <= SERVICE + BALL_RADIUS:
        image_left = cx < CENTRE
        own_left = image_left if side == 'near' else not image_left
        return 'left service box' if own_left else 'right service box'
    return 'backcourt'


def zone(homography, xy, uncertainty_px=0.0):
    """Where an image point lies on the court, with its measurement uncertainty:
    {side, zone, court_xy, metres_per_pixel, uncertainty_metres, margin_metres (distance beyond which the zone would
    change: to the singles court's edge, or to the service line), uncertain, candidates}.
    The zone follows the rules: the court's lines are part of the court and a ball touching a line is in. When the
    point lies within uncertainty_px (the measured error of the court fit and the ball's position) of a boundary,
    uncertain is true and candidates lists the zones on both sides: the observer decides from other evidence (a
    ball the opponent played on, with the rally continuing, was not out)."""
    cx, cy = to_court(homography, xy)
    per_pixel = float(np.hypot(*np.subtract(to_court(homography, (xy[0] + 1, xy[1])), (cx, cy))))
    side = 'far' if cy < NET else 'near'
    name = _name(cx, cy, side)
    band = float(uncertainty_px) * per_pixel
    edge = min(cx - (ALLEY - BALL_RADIUS), (DOUBLES - ALLEY + BALL_RADIUS) - cx, cy + BALL_RADIUS, LENGTH + BALL_RADIUS - cy)
    service = abs(abs(cy - NET) - (SERVICE + BALL_RADIUS))
    margin = min(abs(edge), service) if name != 'out' else abs(edge)
    candidates = {name}
    if band > 0:
        for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            px, py = to_court(homography, (xy[0] + uncertainty_px * np.cos(angle), xy[1] + uncertainty_px * np.sin(angle)))
            candidates.add(_name(px, py, side))
    return dict(side=side, zone=name, court_xy=[round(cx, 2), round(cy, 2)], metres_per_pixel=round(per_pixel, 3),
                uncertainty_metres=round(band, 3), margin_metres=round(margin, 3), uncertain=len(candidates) > 1,
                candidates=sorted(candidates))


def line_residual(frame, homography, samples=12, search=4):
    """Typical distance (pixels) between the fitted court lines and the painted ones: along each fitted line the
    brightest pixel within search pixels across it is taken as the painted line's centre, and the robust spread
    (1.4826 x median absolute offset, the standard deviation for normal errors) of those offsets is returned, so a
    player or shadow over a line does not count. search only bounds where to look; it is not a tolerance."""
    import cv2
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
    h, w = grey.shape
    offsets = []
    for name, a, b in lines(homography):
        if name == 'net':
            continue
        a, b = np.array(a), np.array(b)
        direction = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        normal = np.array([-direction[1], direction[0]])
        for t in np.linspace(0.1, 0.9, samples):
            centre = a + t * (b - a)
            values = []
            for d in range(-search, search + 1):
                x, y = (centre + d * normal).round().astype(int)
                values.append(grey[y, x] if 0 <= x < w and 0 <= y < h else -1)
            offsets.append(int(np.argmax(values)) - search)
    return float(1.4826 * np.median(np.abs(offsets))) if offsets else None


def lines(homography):
    """Image segments of the court's lines: [(name, (x0, y0), (x1, y1))]."""
    segments = [('far baseline', (0, 0), (DOUBLES, 0)), ('near baseline', (0, LENGTH), (DOUBLES, LENGTH)),
                ('doubles sideline', (0, 0), (0, LENGTH)), ('doubles sideline', (DOUBLES, 0), (DOUBLES, LENGTH)),
                ('singles sideline', (ALLEY, 0), (ALLEY, LENGTH)),
                ('singles sideline', (DOUBLES - ALLEY, 0), (DOUBLES - ALLEY, LENGTH)),
                ('far service line', (ALLEY, NET - SERVICE), (DOUBLES - ALLEY, NET - SERVICE)),
                ('near service line', (ALLEY, NET + SERVICE), (DOUBLES - ALLEY, NET + SERVICE)),
                ('centre service line', (CENTRE, NET - SERVICE), (CENTRE, NET + SERVICE)),
                ('net', (0, NET), (DOUBLES, NET))]
    return [(name, to_image(homography, a), to_image(homography, b)) for name, a, b in segments]


def draw(frame, homography, scale=1.0, colour=(0, 255, 255)):
    """The court's lines drawn on a copy of a BGR frame (already scaled by scale)."""
    import cv2
    out = frame.copy()
    for name, a, b in lines(homography):
        cv2.line(out, (int(a[0] * scale), int(a[1] * scale)), (int(b[0] * scale), int(b[1] * scale)),
                 (255, 0, 255) if name == 'net' else colour, 1)
    return out


def bounce_uncertainty(homography, xy, fit_px, speed_px_per_frame):
    """Standard error (pixels) of a bounce point, combined from what is measured: the court fit (fit_px, from
    line_residual), the ball's own image radius there (its centre can lie anywhere within it), and timing (the
    bounce falls somewhere within a frame interval: the ball's speed times 1/sqrt(12) frame, the standard deviation
    of a uniform error)."""
    cx, cy = to_court(homography, xy)
    per_pixel = float(np.hypot(*np.subtract(to_court(homography, (xy[0] + 1, xy[1])), (cx, cy))))
    ball_px = BALL_RADIUS / per_pixel
    timing_px = float(speed_px_per_frame or 0.0) / np.sqrt(12)
    return float(np.sqrt((fit_px or 0.0) ** 2 + ball_px ** 2 + timing_px ** 2))
