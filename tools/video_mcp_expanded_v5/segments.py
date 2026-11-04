"""v4: exact-frame segments of a source video, so tools that load a whole video (SAM3, D4RT: at most 600 s)
run on long videos one span at a time instead of on the whole film."""
import json
from pathlib import Path
import subprocess

MAX_SEGMENT_SECONDS = 600   # the SAM3/D4RT whole-video cap; a segment never exceeds it


def cut_segment(inspector, video_path, start_frame, end_frame):
    video = inspector._load(video_path)
    n, elapsed = video['frame_count'], video['elapsed']
    if type(start_frame) is not int or type(end_frame) is not int or not 0 <= start_frame <= end_frame < n:
        raise ValueError(f'Give integer source frames with 0 <= start_frame <= end_frame <= {n - 1}')
    span = elapsed[end_frame] - elapsed[start_frame]
    if span > MAX_SEGMENT_SECONDS:
        raise ValueError(f'The span is {span:.0f} s; a segment may cover at most {MAX_SEGMENT_SECONDS} s. '
                         'Cut the part the question needs, or several separate segments.')
    folder = inspector.workspace / 'segments'; folder.mkdir(exist_ok=True)
    name = f'{Path(video_path).stem}_{start_frame}_{end_frame}.mp4'
    out = folder / name
    rate = (len(elapsed) - 1) / elapsed[-1] if elapsed[-1] > 0 else 25.0
    frames = end_frame - start_frame + 1
    if not out.is_file():
        tmp = out.with_suffix('.tmp.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-noautorotate', '-i', video['decode_path'], '-an',
                        '-vf', f'select=between(n\\,{start_frame}\\,{end_frame}),setpts=N/FRAME_RATE/TB',
                        '-r', f'{rate:.6f}', '-frames:v', str(frames), '-c:v', 'libx264', '-crf', '12',
                        '-preset', 'veryfast', '-pix_fmt', 'yuv420p', str(tmp)], check=True)
        tmp.replace(out)
    relative = str(out.relative_to(inspector.workspace))
    made = inspector._load(relative)['frame_count']
    if made != frames:
        out.unlink(missing_ok=True)
        raise ValueError(f'Segment has {made} frames, expected {frames}; try a slightly different span')
    index_path = folder / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index[relative] = dict(source=video_path, source_start_frame=start_frame, source_end_frame=end_frame)
    index_path.write_text(json.dumps(index, indent=1))
    return dict(segment_path=relative, source_video=video_path, source_start_frame=start_frame,
                source_end_frame=end_frame, frames=frames, seconds=round(span, 3),
                mapping='segment frame i = source frame ' + str(start_frame) + ' + i')
