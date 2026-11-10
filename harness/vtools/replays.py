"""vt replays: later parts of the video that re-show an earlier moment (replays, slow-motion repeats, recaps), with the
speed of the re-showing.

Method: frames are embedded with SigLIP 2 (vtools.search's model) at up to 8 per second; cuts are where consecutive
frames are unusually dissimilar. For each later shot, the best monotonic alignment onto everything before it is found
by dynamic programming (each later frame maps to an earlier frame at or after the previous one's match - time runs
forward in both, at any slower or up to 3x faster speed). An alignment counts only if
  (1) its order matters: it beats the same shot with its frames shuffled in time (SHUFFLES shuffles; the bar is their
      mean + z SD with z for a 5% family-wise error over all shots tested, Bonferroni) - a generic look-alike (same court, same studio) matches as well
      in any order, a replay does not; and
  (2) the matched frames are as similar as the clip's own frames are to themselves one second later in the same shot
      (the median of that, measured on this clip) - so a replay looks like the original, not just like the venue.
Speed = original duration / replay duration (0.25 = four times slower). Raw evidence: it says which spans match, the
strips let you see it.
"""
import os

import numpy as np
from PIL import Image

from . import media, search
from .index import file_key

MAX_RATE = 8.0       # frames per second embedded: a 1-s replay still has 8 frames to align
MAX_FRAMES = 2400    # long videos: the rate drops to keep the embedding pass bounded (~2-3 min)
MAX_JUMP = 3         # an alignment step may advance the original by 0-3 frames: replays are slower or up to 3x faster
SHUFFLES = 100       # enough shuffles for a stable mean and SD of the shuffled-order score
MIN_SHOT_S = 0.5     # shorter "shots" are transition flicker (wipes, logos), not something that can be re-shown


def _embed(video, info, rate):
    path = os.path.join(search.CACHE, f'{file_key(video)}_{search.MODEL.replace("/", "_")}_r{rate:.2f}.npz')
    if os.path.exists(path):
        d = np.load(path)
        return d['times'], d['emb'].astype(np.float32)
    import torch
    model, proc, dev, dtype = search._load()
    times, chunks, batch = [], [], []

    def flush():
        with torch.no_grad():
            px = proc(images=batch, return_tensors='pt')['pixel_values'].to(dev, dtype)
            f = search._features(model.get_image_features(pixel_values=px)).float()
            chunks.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy().astype(np.float16))
        batch.clear()

    for t, arr in media.frames_at_rate(video, 0.0, info['duration'], rate, width=512, info=info):
        times.append(t)
        batch.append(Image.fromarray(arr))
        if len(batch) == search.BATCH:
            flush()
    if batch:
        flush()
    os.makedirs(search.CACHE, exist_ok=True)
    times, emb = np.array(times, np.float32), np.concatenate(chunks)
    tmp = path + f'.{os.getpid()}.tmp.npz'
    np.savez(tmp, times=times, emb=emb)
    os.replace(tmp, path)
    return times, emb.astype(np.float32)


def _align(S):
    """Best monotonic path through S (rows = earlier frames, cols = later frames): returns (mean sim, row per col)."""
    k, m = S.shape
    score = S[:, 0].copy()
    back = np.zeros((k, m), np.int32)
    for j in range(1, m):
        best, arg = score.copy(), np.arange(k)
        for d in range(1, MAX_JUMP + 1):            # come from i-d (the original advanced d frames)
            sh = np.full(k, -np.inf)
            sh[d:] = score[:-d]
            better = sh > best
            best[better], arg[better] = sh[better], (np.arange(k) - d)[better]
        score = best + S[:, j]
        back[:, j] = arg
    i = int(np.argmax(score))
    path = [i]
    for j in range(m - 1, 0, -1):
        i = int(back[i, j])
        path.append(i)
    return float(score.max()) / m, path[::-1]


def replays(video, top=6):
    info = media.probe(video)
    rate = min(MAX_RATE, MAX_FRAMES / max(info['duration'], 1.0))
    times, E = _embed(video, info, rate)
    n = len(times)
    if n < 8:
        raise SystemExit('Video too short')
    adj = np.einsum('ij,ij->i', E[:-1], E[1:])
    med = float(np.median(adj))
    mad = 1.4826 * float(np.median(np.abs(adj - med)))
    cut = adj < med - 3 * mad                         # robust 3-sigma outlier = a cut (standard rule)
    bounds = [0] + [i + 1 for i in np.nonzero(cut)[0]] + [n]
    shots = [(a, b) for a, b in zip(bounds, bounds[1:]) if (b - a) / rate >= MIN_SHOT_S]
    # reference similarity: how alike the clip's frames are to themselves one second later within a shot (median) - a
    # re-shown moment must match its original at least that closely, or it is only a look-alike (same venue, same bench).
    # Measured on each clip, so it adapts to the source's own quality and motion.
    lag = max(1, int(round(rate)))
    same = []
    for a_, b_ in shots:
        if b_ - a_ > lag:
            same.extend(np.einsum('ij,ij->i', E[a_:b_ - lag], E[a_ + lag:b_]).tolist())
    if not same or not cut.any():
        return dict(command='replays', embedded_fps=round(rate, 2), cuts=int(cut.sum()),
                    replays=['none found (no cuts or no shot longer than a second)'])
    ref = float(np.median(same))
    from scipy.stats import norm
    later = [sh for sh in shots if sh[0] >= int(round(2 * rate))]
    # order test: the alignment must beat the time-shuffled shot by z standard deviations of the shuffles, z set by a
    # family-wise 5% error rate over all shots tested (Bonferroni) - so a long clip with many shots does not flood
    z = float(norm.ppf(1 - 0.05 / max(1, len(later))))
    rng = np.random.default_rng(0)
    found = []
    for a, b in later:                                # (shots in the first 2 s have nothing earlier to re-show)
        S = E[:a] @ E[a:b].T                          # earlier frames x this shot
        sim, path = _align(S)
        if sim < ref:
            continue
        sh = np.array([_align(S[:, rng.permutation(b - a)])[0] for _ in range(SHUFFLES)])
        null = float(sh.mean() + z * sh.std())
        if sim <= null:
            continue
        o0, o1 = times[path[0]], times[path[-1]] + 1 / rate
        r0, r1 = times[a], times[b - 1] + 1 / rate
        found.append(dict(replay=(round(float(r0), 2), round(float(r1), 2)),
                          original=(round(float(o0), 2), round(float(o1), 2)),
                          speed=round(float((o1 - o0) / max(r1 - r0, 1e-6)), 2), similarity=round(sim, 3),
                          beats_shuffled_by=round(sim - null, 3), path=[int(times[p] * 100) / 100 for p in path]))
    # adjacent later shots that continue the same original (a replay split by a cut) are kept separate but listed in order
    found.sort(key=lambda r: r['replay'][0])
    found = sorted(found, key=lambda r: -r['beats_shuffled_by'] * (r['replay'][1] - r['replay'][0]))[:top]
    found.sort(key=lambda r: r['replay'][0])
    images = []
    for k, r in enumerate(found[:4], 1):
        tiles, labels = [], []
        idx = np.linspace(0, len(r['path']) - 1, 6).round().astype(int)
        for j in idx:                                  # top row: the replay; bottom row: the frame each one matches
            t_ = r['replay'][0] + j / rate
            tiles.append(media.frame_at(video, float(t_), info=info))
            labels.append(f'replay {t_:.2f}s')
        for j in idx:
            o = r['path'][j]
            tiles.append(media.frame_at(video, float(o), info=info))
            labels.append(f'original {o:.2f}s')
        images.append(media.save(media.sheet(tiles, labels, 6, f'P{k}: {r["replay"][0]}-{r["replay"][1]}s re-shows '
                                             f'{r["original"][0]}-{r["original"][1]}s (top: replay, bottom: matched '
                                             'original)', 320), f'replays_P{k}.jpg'))
    return dict(command='replays', embedded_fps=round(rate, 2), cuts=int(cut.sum()), images=images,
                note='A later shot counts as re-showing an earlier moment when its frames match the earlier ones IN '
                     'ORDER (better than the same shot shuffled in time, 100 shuffles) and as closely as the clip '
                     'matches itself one second later within a shot. speed below 1 = slow motion (0.25 = four times slower). A '
                     'replay of a replay is listed too (its original may itself be a replay). Look at the strips.',
                reference_similarity=round(ref, 3),
                replays=[f"P{k}: {r['replay'][0]}-{r['replay'][1]}s re-shows {r['original'][0]}-{r['original'][1]}s "
                         f"at speed {r['speed']} (similarity {r['similarity']}, beats shuffled order by "
                         f"{r['beats_shuffled_by']})" for k, r in enumerate(found, 1)] or ['none found'])
