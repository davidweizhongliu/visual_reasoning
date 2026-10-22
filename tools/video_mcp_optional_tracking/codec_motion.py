"""Inspect exported codec block vectors over time; never infer object identities."""

import gzip
import io
import json
import math
from pathlib import Path
import shutil
import sys
import uuid

import numpy as np
from PIL import Image, ImageDraw

from sam3_stage import file_sha256
from video_evidence import artifact_path


VECTOR_FIELDS = ['source', 'w', 'h', 'src_x', 'src_y', 'dst_x', 'dst_y',
                 'motion_x', 'motion_y', 'motion_scale']
LIMITATION = (
    'Codec vectors are block prediction offsets, not optical flow, object identities, '
    'or contacts. Arrows are oriented toward increasing time using the reference sign, '
    'but exact reference-frame indices/distances are unavailable: these are pixels per '
    'reference displacement, NOT pixels/frame or velocity. Do not chain arrows into '
    'an identity track. Small objects may have no independent block; camera motion, '
    'occlusion and coding choices affect vectors. Missing vectors do not imply no motion. '
    'Residuals subtract a full-frame median separately for past/future references; this '
    'is a rough translation correction, not zoom/rotation compensation. Verify hypotheses '
    'against CLEAN panels before selecting a geometric seed.'
)


def forward_offsets(rows):
    """Convert decoder current->reference offsets to a forward-oriented display."""
    scales = rows['motion_scale'].astype(float)
    if np.any(scales <= 0):
        raise ValueError('Invalid codec vector motion_scale')
    offsets = np.column_stack((rows['motion_x'], rows['motion_y'])).astype(float) / scales[:, None]
    return offsets * np.sign(rows['source'])[:, None]


def extract(path, start, count, roi):
    """Child process: decode original packets; export vectors, never re-encode."""
    import av

    frames = []
    total_vectors = 0
    with av.open(path, options={'protocol_whitelist': 'file,pipe'}) as container:
        stream = container.streams.video[0]
        stream.codec_context.options = {'flags2': '+export_mvs'}
        stream.codec_context.thread_count = 1
        codec = stream.codec_context.name
        for index, frame in enumerate(container.decode(stream)):
            if index < start:
                continue
            if index >= start + count:
                break
            if frame.pts is None:
                raise ValueError('Decoded frame lacks a timestamp')
            item = dict(frame_index=index, pts_seconds=float(frame.pts * frame.time_base),
                        width=frame.width, height=frame.height, key_frame=bool(frame.key_frame),
                        picture_type=av.video.frame.PictureType(frame.pict_type).name,
                        full_frame_vector_count=0, median_forward_offset={}, vectors=[])
            side = frame.side_data.get('MOTION_VECTORS')
            if side is not None:
                rows = side.to_ndarray()
                item['full_frame_vector_count'] = len(rows)
                if len(rows):
                    offsets = forward_offsets(rows)
                    for direction in (-1, 1):
                        group = np.sign(rows['source']) == direction
                        if group.any():
                            item['median_forward_offset'][str(direction)] = np.median(offsets[group],axis=0).tolist()
                    # Include blocks intersecting the ROI, even when their centers lie outside it.
                    x,y = rows['dst_x'].astype(float), rows['dst_y'].astype(float)
                    w,h = rows['w'].astype(float), rows['h'].astype(float)
                    keep = ((x+w/2 > roi[0]) & (x-w/2 < roi[2]) &
                            (y+h/2 > roi[1]) & (y-h/2 < roi[3]))
                    item['vectors'] = [[int(row[name]) for name in VECTOR_FIELDS] for row in rows[keep]]
                    total_vectors += len(item['vectors'])
                    if total_vectors > 200000:
                        raise ValueError('Too many codec vectors; select a smaller ROI or shorter window')
            frames.append(item)
    if len(frames) != count:
        raise ValueError('Decoder returned an unexpected source frame count')
    return dict(codec=codec, decoder_version=av.__version__, frames=frames, vector_fields=VECTOR_FIELDS)


def vectors_for_frame(frame, view):
    vectors = []
    for row in frame['vectors']:
        source,w,h,sx,sy,dx,dy,mx,my,scale = row
        if not source or scale <= 0:
            continue
        sign = -1 if source < 0 else 1
        raw = [sign*mx/scale, sign*my/scale]
        median = frame['median_forward_offset'].get(str(sign), [0,0])
        residual = [raw[0]-median[0],raw[1]-median[1]]
        delta = raw if view == 'raw' else residual
        vectors.append(dict(destination_xy=[dx,dy], block_wh=[w,h], reference_direction=sign,
                            forward_offset_xy=raw, residual_offset_xy=residual,
                            display_offset_xy=delta, magnitude=math.hypot(*delta)))
    return vectors


def draw_arrow(draw, start, delta, color, gain=1):
    end = (start[0]+delta[0]*gain, start[1]+delta[1]*gain)
    draw.line([start,end], fill=color, width=2)
    length = math.hypot(end[0]-start[0],end[1]-start[1])
    if length >= 2:
        angle = math.atan2(end[1]-start[1],end[0]-start[0])
        for turn in (-.55,.55):
            point = (end[0]-4*math.cos(angle+turn),end[1]-4*math.sin(angle+turn))
            draw.line([end,point],fill=color,width=2)


def jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer,'JPEG',quality=95)
    return buffer.getvalue()


def temporal_heatmap(report, roi, view, minimum):
    """Time versus horizontal/vertical position; no inferred cross-frame association."""
    bins = 32
    values = np.zeros((len(report['frames']),2,bins))
    for row,frame in enumerate(report['frames']):
        for vector in vectors_for_frame(frame,view):
            x,y = vector['destination_xy']
            if not (roi[0] <= x < roi[2] and roi[1] <= y < roi[3]) or vector['magnitude'] < minimum:
                continue
            for axis,position in enumerate((x,y)):
                index = min(bins-1,int(bins*(position-roi[axis])/(roi[axis+2]-roi[axis])))
                values[row,axis,index] = max(values[row,axis,index],vector['magnitude'])
    maximum = float(values.max())
    row_height = 20
    canvas = Image.new('RGB',(664,96+len(values)*row_height),'#161616')
    draw = ImageDraw.Draw(canvas)
    draw.text((4,4),'CODEC ACTIVITY OVER TIME - position bins, not linked object tracks',fill='white')
    draw.text((110,22),f'X position {roi[0]} .. {roi[2]}',fill='white')
    draw.text((390,22),f'Y position {roi[1]} .. {roi[3]}',fill='white')
    for row,frame in enumerate(report['frames']):
        top = 42+row*row_height
        draw.text((4,top+3),f'f{frame["frame_index"]} {frame["seconds"]:.3f}s',fill='white')
        for axis,left in enumerate((110,390)):
            for column,value in enumerate(values[row,axis]):
                fraction = value/maximum if maximum else 0
                color = ((int(255*fraction),int(220*fraction),80) if value else '#303030')
                draw.rectangle((left+column*8,top,left+column*8+7,top+row_height-2),fill=color)
        if not frame['vectors']:
            draw.text((114,top+3),'NO EXPORTED ROI VECTORS',fill='white')
    draw.text((4,canvas.height-40),
              f'Cell = max {view} offset magnitude; dark=0/filtered, yellow={maximum:.2f} px/ref',fill='white')
    draw.text((4,canvas.height-24),'All ROI vectors above threshold; arrow cap does not affect this plot. Not velocity.',fill='white')
    return jpeg(canvas)


def inspect_codec_motion(inspector, video_path, start_frame=0, frame_count=12,
                         roi=None, vector_view='residual', min_magnitude=1,
                         max_arrows=64, arrow_gain=2, zoom=2):
    video = inspector._load(video_path)
    if type(start_frame) is not int or type(frame_count) is not int or not 2 <= frame_count <= 24:
        raise ValueError('Provide a start_frame and frame_count between 2 and 24')
    if not 0 <= start_frame <= video['frame_count']-frame_count:
        raise ValueError('Frame window lies outside the video')
    roi = [0,0,video['width'],video['height']] if roi is None else roi
    if (len(roi) != 4 or any(type(v) is not int for v in roi) or
            not 0 <= roi[0] < roi[2] <= video['width'] or
            not 0 <= roi[1] < roi[3] <= video['height']):
        raise ValueError('roi must be a valid source-pixel [left,top,right,bottom] crop')
    if vector_view not in {'raw','residual'}:
        raise ValueError('vector_view must be raw or residual')
    if not math.isfinite(min_magnitude) or not 0 <= min_magnitude <= 1000:
        raise ValueError('min_magnitude must be finite and 0..1000')
    if type(max_arrows) is not int or not 1 <= max_arrows <= 256:
        raise ValueError('max_arrows must be 1..256')
    if not math.isfinite(arrow_gain) or not 1 <= arrow_gain <= 8:
        raise ValueError('arrow_gain must be 1..8')
    if not math.isfinite(zoom) or not 1 <= zoom <= 6:
        raise ValueError('zoom must be 1..6')
    # The existing command timeout also bounds decoder hangs and long prefix decoding.
    try:
        raw = inspector._run([sys.executable,str(Path(__file__).resolve()),'--decode',
                              video['path'],str(start_frame),str(frame_count),json.dumps(roi)])
    except ValueError as exc:
        if "No module named 'av'" in str(exc):
            raise ValueError('Codec motion requires av==19.0.0 in VR_VIDEO_PYTHON; install the replica dependencies') from exc
        raise
    report = json.loads(raw)
    for frame in report['frames']:
        index = frame['frame_index']
        if (abs(frame['pts_seconds']-video['pts'][index]) > 1e-5 or
                (frame['width'],frame['height']) != (video['width'],video['height'])):
            raise ValueError('Codec decoder disagrees with the source timeline or dimensions')
        frame['seconds'] = video['elapsed'][index]
    digest = file_sha256(Path(video['path']))
    report.update(schema_version=1, source_sha256=digest,
                  source_video=Path(video['path']).relative_to(inspector.workspace).as_posix(),
                  roi=roi, start_frame=start_frame, frame_count=frame_count,
                  vector_view=vector_view, min_magnitude=min_magnitude,
                  max_arrows=max_arrows, arrow_gain=arrow_gain, zoom=zoom, limitation=LIMITATION)
    selected_indices = list(range(start_frame,start_frame+frame_count))
    clean = {}
    for meta,data in inspector.inspect_frames(video_path,frame_indices=selected_indices,roi=roi,tile_width=640):
        with Image.open(io.BytesIO(data)) as sheet:
            for frame in meta['frames']:
                clean[frame['frame_index']] = sheet.crop(frame['sheet_image_box'])
    scale = min(zoom,512/(roi[2]-roi[0]),512/(roi[3]-roi[1]))
    width,height = max(1,round((roi[2]-roi[0])*scale)),max(1,round((roi[3]-roi[1])*scale))
    sx,sy = width/(roi[2]-roi[0]),height/(roi[3]-roi[1])
    pages = []
    timeline = []
    for offset in range(0,frame_count,4):
        batch = report['frames'][offset:offset+4]
        sheet = Image.new('RGB',(2*width,len(batch)*(height+28)+34),'#161616')
        mapping = []
        for row,frame in enumerate(batch):
            index = frame['frame_index']
            tile = clean[index].resize((width,height),Image.Resampling.NEAREST)
            annotated = tile.copy()
            ad = ImageDraw.Draw(annotated)
            vectors = vectors_for_frame(frame,vector_view)
            visible = [v for v in vectors if
                       roi[0] <= v['destination_xy'][0] < roi[2] and
                       roi[1] <= v['destination_xy'][1] < roi[3] and v['magnitude'] >= min_magnitude]
            visible.sort(key=lambda v:-v['magnitude'])
            chosen = visible[:max_arrows]
            for v in chosen:
                x,y = v['destination_xy']
                point = ((x-roi[0])*sx,(y-roi[1])*sy)
                delta = (v['display_offset_xy'][0]*sx,v['display_offset_xy'][1]*sy)
                draw_arrow(ad,point,delta,'cyan' if v['reference_direction'] < 0 else 'magenta',arrow_gain)
            top = row*(height+28)
            sheet.paste(tile,(0,top+28))
            sheet.paste(annotated,(width,top+28))
            draw = ImageDraw.Draw(sheet)
            draw.text((4,top+4),f'CLEAN f{index} {frame["seconds"]:.3f}s',fill='white')
            label = f'{vector_view.upper()} {frame["picture_type"]} arrows {len(chosen)}/{len(visible)}'
            draw.text((width+4,top+4),label,fill='white')
            if not frame['vectors']:
                draw.text((width+4,top+32),'NO EXPORTED VECTORS IN ROI',fill='yellow')
            elif not chosen:
                draw.text((width+4,top+32),'NO ARROWS PASS DISPLAY FILTER',fill='yellow')
            summary = dict(frame_index=index, seconds=frame['seconds'], picture_type=frame['picture_type'],
                           key_frame=frame['key_frame'], roi_vector_count=len(vectors),
                           full_frame_vector_count=frame['full_frame_vector_count'],
                           arrows_shown=len(chosen), eligible_arrow_count=len(visible),
                           median_forward_offset=frame['median_forward_offset'],
                           p95_display_magnitude=float(np.percentile([v['magnitude'] for v in vectors],95)) if vectors else None,
                           strongest_vectors=chosen[:4])
            timeline.append(summary)
            mapping.append(dict(summary,roi=roi,rendered_scale_xy=[sx,sy],
                                clean_sheet_box=[0,top+28,width,top+28+height],
                                annotated_sheet_box=[width,top+28,2*width,top+28+height]))
        ImageDraw.Draw(sheet).text((4,sheet.height-28),
            f'Cyan: past ref | Magenta: future ref | arrow gain {arrow_gain:g}x',fill='white')
        pages.append((dict(frames=mapping,vector_view=vector_view,arrow_gain=arrow_gain,
                           sheet_width=sheet.width,sheet_height=sheet.height,limitation=LIMITATION),jpeg(sheet)))
    report_id = uuid.uuid4().hex
    directory = artifact_path(inspector.workspace,'codec_motion_reports')
    directory.mkdir(exist_ok=True)
    relative = f'codec_motion_reports/{report_id}.json.gz'
    target = artifact_path(inspector.workspace,relative)
    with gzip.open(target,'wt',encoding='utf-8') as out:
        json.dump(report,out,separators=(',',':'),allow_nan=False)
    report_hash = file_sha256(target)
    for number,(metadata,_) in enumerate(pages,1):
        metadata.update(codec_report_path=relative,codec_report_sha256=report_hash,
                        codec=report['codec'],sheet_number=number,sheet_count=len(pages))
    summary = dict(codec=report['codec'],codec_report_path=relative,codec_report_sha256=report_hash,
                   source_sha256=digest,roi=roi,vector_view=vector_view,
                   status='vectors_available' if any(f['vectors'] for f in report['frames']) else 'no_exported_vectors',
                   temporal_summary=timeline,limitation=LIMITATION,
                   summary_image_note='Derived time-versus-X/Y activity plots using all ROI vectors above threshold; '
                                      'not linked trajectories or another source-frame inspection.')
    return pages, summary, temporal_heatmap(report,roi,vector_view,min_magnitude)


def preserve_codec_reports(workspace, trace_dir, inspections):
    """Export only reports referenced by registered codec inspections, with hashes."""
    exported = set()
    for inspection in inspections.values():
        relative = inspection.get('codec_report_path')
        if relative is None:
            continue
        path = Path(relative)
        if path.parent != Path('codec_motion_reports') or not path.name.endswith('.json.gz'):
            raise ValueError('Unexpected codec report location')
        source = artifact_path(workspace,path)
        if file_sha256(source) != inspection.get('codec_report_sha256'):
            raise ValueError('Codec report changed before trace export')
        if relative in exported:
            continue
        destination = trace_dir/path
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source,destination)
        exported.add(relative)
    return len(exported)


if __name__ == '__main__':
    if len(sys.argv) != 6 or sys.argv[1] != '--decode':
        raise SystemExit('Internal codec vector decoder')
    print(json.dumps(extract(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),json.loads(sys.argv[5]))))
