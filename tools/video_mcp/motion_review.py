"""Session-local motion reports and source-pixel seed inspection; no target selection."""

from copy import deepcopy
import io
import json
import math
from pathlib import Path
import threading
import uuid

from PIL import Image, ImageDraw

from sam3_stage import file_sha256


class MotionReports:
    def __init__(self, inspector):
        self.inspector = inspector
        self.reports = {}
        self.inspected = set()
        self.events = []
        self.lock = threading.RLock()
        audit = self.inspector.workspace / 'motion_requests.json'
        if audit.is_symlink():
            raise ValueError('Motion audit path cannot be a symlink')
        if audit.exists():
            restored = json.loads(audit.read_text())
            self.reports, self.events = restored['reports'], restored['events']
            self.inspected = {(e['motion_report_id'], e['candidate_id']) for e in self.events
                              if e['action'] == 'inspection_returned'}

    def _audit(self):
        path = self.inspector.workspace / 'motion_requests.json'
        if path.is_symlink():
            raise ValueError('Motion audit path cannot be a symlink')
        reports = deepcopy(self.reports)
        for report in reports.values():
            source_path = Path(report['source_video'])
            report['source_video'] = (source_path.relative_to(self.inspector.workspace).as_posix()
                                      if source_path.is_absolute() else source_path.as_posix())
        temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        temporary.write_text(json.dumps(dict(schema_version=1, reports=reports,
                                             events=self.events), indent=2) + '\n')
        temporary.replace(path)

    def register(self, report):
        with self.lock:
            report_id = uuid.uuid4().hex
            self.reports[report_id] = deepcopy(report)
            self._audit()
        return report_id

    def _candidate(self, report_id, candidate_id):
        report = self.reports.get(report_id)
        if report is None:
            raise ValueError('Unknown motion_report_id; generate candidates in this session first')
        candidate = next((c for c in report['candidates'] if c['candidate_id'] == candidate_id), None)
        if candidate is None:
            raise ValueError('Unknown candidate_id in this motion report')
        return report, candidate

    def _video(self, report, video_path=None):
        video = self.inspector._load(video_path or report['source_video'])
        if (file_sha256(Path(video['path'])) != report['source_sha256'] or
                (video['width'], video['height']) != (report['width'], report['height'])):
            raise ValueError('Motion report does not match the source video')
        return video

    def inspect(self, report_id, candidate_id, zoom=4):
        if not math.isfinite(zoom) or not 1 <= zoom <= 6:
            raise ValueError('zoom must be finite and between 1 and 6')
        with self.lock:
            report, candidate = self._candidate(report_id, candidate_id)
            video = self._video(report)
            seed = candidate['seed']
            n = min(5, video['frame_count'])
            start = max(0, min(seed['frame_index'] - n//2, video['frame_count'] - n))
            indices = list(range(start, start+n))
            observations = {o['frame_index']: o for o in candidate['observations']}
            boxes = [o['box_xyxy'] for i, o in observations.items() if i in indices]
            roi = [max(0, min(b[0] for b in boxes)-40), max(0, min(b[1] for b in boxes)-40),
                   min(video['width'], max(b[2] for b in boxes)+40),
                   min(video['height'], max(b[3] for b in boxes)+40)]
            # Decode exact frames using the existing scoped source-frame tool. Its
            # returned tile coordinates exclude headers; enlarge pixels, not labels.
            source, jpeg = self.inspector.frames(video['path'], frame_indices=indices,
                                                 roi=roi, tile_width=640)
            scale = min(zoom, 512/(roi[2]-roi[0]), 512/(roi[3]-roi[1]))
            width, height = max(1, round((roi[2]-roi[0])*scale)), max(1, round((roi[3]-roi[1])*scale))
            sheet = Image.new('RGB', (2*width, n*(height+28)), '#161616')
            draw = ImageDraw.Draw(sheet)
            mapping = []
            with Image.open(io.BytesIO(jpeg)) as source_sheet:
                for row, item in enumerate(source['frames']):
                    index = item['frame_index']
                    tile = source_sheet.crop(item['sheet_image_box']).resize((width,height), Image.Resampling.NEAREST)
                    top = row*(height+28)
                    for col, title in enumerate(['CLEAN', 'MOTION POINT']):
                        sheet.paste(tile, (col*width, top+28))
                        draw.text((col*width+4, top+4), f'{title} f{index} {item["seconds"]:.3f}s', fill='white')
                    obs = observations.get(index)
                    if obs:
                        x = width + (obs['point_xy'][0]-roi[0])*width/(roi[2]-roi[0])
                        y = top+28 + (obs['point_xy'][1]-roi[1])*height/(roi[3]-roi[1])
                        draw.ellipse((x-6,y-6,x+6,y+6), outline='red', width=2)
                        draw.text((width+4, top+31), 'SEED' if index == seed['frame_index'] else 'observed point', fill='red')
                    else:
                        draw.text((width+4, top+31), 'NO OBSERVATION', fill='yellow')
                    mapping.append(dict(frame_index=index, seconds=item['seconds'], roi=roi,
                                        point_xy=obs['point_xy'] if obs else None,
                                        is_seed=index == seed['frame_index'],
                                        rendered_scale_xy=[width/(roi[2]-roi[0]),height/(roi[3]-roi[1])],
                                        clean_sheet_box=[0,top+28,width,top+28+height],
                                        annotated_sheet_box=[width,top+28,2*width,top+28+height]))
            output = io.BytesIO()
            sheet.save(output, 'JPEG', quality=95)
            self.inspected.add((report_id,candidate_id))
            self.events.append(dict(action='inspection_returned', motion_report_id=report_id,
                                    candidate_id=candidate_id, frame_indices=indices, seed=deepcopy(seed)))
            self._audit()
            return dict(motion_report_id=report_id, candidate_id=candidate_id, seed=deepcopy(seed),
                        verification_status='unverified', frames=mapping,
                        note='Magnified source crops. Read CLEAN first; the marker is a motion hypothesis, '
                             'not a mask or confirmed identity. Choose this candidate only if its seed lies '
                             'inside your intended object and nearby frames support that identity. '
                             'Otherwise inspect another candidate or generate a different window/ROI.',
                        submit_arguments=dict(video_path=Path(video['path']).relative_to(self.inspector.workspace).as_posix(),
                                              motion_report_id=report_id, candidate_id=candidate_id)), output.getvalue()

    def resolve_seed(self, video_path, report_id, candidate_id):
        with self.lock:
            report, candidate = self._candidate(report_id,candidate_id)
            if (report_id,candidate_id) not in self.inspected:
                raise ValueError('Call video_motion_inspect for this candidate before submitting it')
            self._video(report,video_path)
            seed = candidate['seed']
            if not any(o['frame_index'] == seed['frame_index'] and o['point_xy'] == seed['point_xy']
                       for o in candidate['observations']):
                raise ValueError('Seed must be an observed source point')
            return deepcopy(seed)

    def submitted(self, report_id, candidate_id, request_id):
        with self.lock:
            self.events.append(dict(action='sam3_submitted', motion_report_id=report_id,
                                    candidate_id=candidate_id, request_id=request_id))
            self._audit()
