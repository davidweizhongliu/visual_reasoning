"""Which court end each listed shot was hit from (tennis_returns_v1, return_ledger; tennis_returns_v2 also
reports static_hit for a shot whose only nearby measured hit is static).

The rally's shots (contact times from workflow_rallies) are matched to the hits measured by ball_hits.py. A shot
matches a measured hit when its time lies inside that hit's cluster of ball detections widened by MATCH_FRAMES
native frames each side (the tracker's own time resolution), the nearest contact winning. The hitter's feet
(bottom centre of the hitter's box) are mapped through the court homography: in front of the net line is the near
end, behind it the far end; without a court the hit's image half is used.

Not measurements of a shot: implied hits (the tracker saw no contact; the rally's structure suggests one) and
static hits (the ball did not move at "contact", usually the tracker on a still player) other than a first hit
after a cut. Such a shot, and any shot with no hit at all, is reported unmeasured with the reason; the workflow
keeps it only with key frames of the stroke. Measured hits during a point that match no listed shot are reported
too, for the observer to check (a missed shot, or not a shot at all).
"""
MATCH_FRAMES = 2


def _real(hit):
    if hit.get('implied'):
        return False, 'only implied by the rally structure; the tracker saw no contact'
    if (hit.get('contact_motion') or {}).get('static') and not (hit.get('start_of_play') or {}).get('first_hit_since_cut'):
        return False, (f'hit {hit["hit_id"]} there is static - the ball did not move at "contact" '
                       f'(largest step {hit["contact_motion"].get("max_step_px")} px), usually the tracker on a player')
    return True, ''


def hitter_end(hit, homography=None):
    """'far' | 'near' for a measured hit, from the hitter's feet on the court (or the image half), with the feet's
    court position in metres when a court is known."""
    box = (hit.get('hitter') or {}).get('box')
    if homography is not None and box and box[3] > box[1]:
        import court as C
        cx, cy = C.to_court(homography, ((box[0] + box[2]) / 2, box[3]))
        return ('far' if cy < C.NET else 'near'), [round(cx, 2), round(cy, 2)]
    return (hit.get('hitter') or {}).get('half'), None


def measure_ends(rallies, hits, fps, homography=None):
    """{point: [per shot: {end, hit_id, contact_seconds, box, feet_court_metres} or {end: None, why_not}]},
    {point: [unlisted real hits during the point]}."""
    slack = MATCH_FRAMES / float(fps)
    out, unlisted = {}, {}
    for r in rallies:
        rows, used = [], set()
        for t in r['shots']:
            near = [h for h in hits if h['window_seconds'][0] - slack <= t <= h['window_seconds'][1] + slack]
            near.sort(key=lambda h: abs(h['contact_seconds'] - t))
            real = [h for h in near if _real(h)[0]]
            if real:
                h = real[0]
                end, feet = hitter_end(h, homography)
                used.add(h['hit_id'])
                rows.append(dict(end=end, hit_id=h['hit_id'], contact_seconds=h['contact_seconds'],
                                 box=(h.get('hitter') or {}).get('box'), feet_court_metres=feet,
                                 offset_seconds=round(t - h['contact_seconds'], 3)))
            elif near:
                static = (near[0].get('contact_motion') or {}).get('static') and not near[0].get('implied')
                rows.append(dict(end=None, why_not=_real(near[0])[1],
                                 **({'static_hit': dict(hit_id=near[0]['hit_id'],
                                                        max_step_px=near[0]['contact_motion'].get('max_step_px'))}
                                    if static else {})))
            else:
                rows.append(dict(end=None, why_not=f'no ball hit was measured within {slack:.2f}s of a cluster'))
        out[r['point']] = rows
        unlisted[r['point']] = [dict(hit_id=h['hit_id'], contact_seconds=h['contact_seconds'],
                                     end=hitter_end(h, homography)[0])
                                for h in hits if r['start_seconds'] <= h['contact_seconds'] <= r['end_seconds']
                                and h['hit_id'] not in used and _real(h)[0]]
    return out, unlisted
