"""Add the Carbon VSTAT runs (self-recorded, YouTube MCQ; bare and MeasureAgent) to the queue once every YouTube MCQ
run of the six Kaggle models has finished (user, 2026-11-16). They go in before HSS-50."""
import json, os, re, subprocess, time
from pathlib import Path
R = Path('/mnt/video/visual_reasoning/runs'); os.chdir(R)
MODELS = ['gpt61sol', 'argon', 'gem38flash', 'gpt61terra', 'hydrogen', 'gem36flash']
MCQ = [f'vstat_yt100_native_{m}_{a}' for m in MODELS for a in ('bare', 'v5')]
while True:
    done = set(Path('_queue_done.txt').read_text().split())
    running = set(re.findall(r'native\.py .*?--name (\S+)', subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout))
    left = [n for n in MCQ if n not in done or n in running]
    if not left:
        plan = json.loads(Path('_queue_plan.json').read_text()); carbon = json.loads(Path('_queue_plan.carbon_pending.json').read_text())
        names = {x['name'] for x in plan}
        add = [c for c in carbon if c['name'] not in names]
        i = next((k for k, x in enumerate(plan) if x['name'].startswith('hss_heldout50')), len(plan))
        plan[i:i] = add
        Path('_queue_plan.json.tmp').write_text(json.dumps(plan, indent=1)); os.replace('_queue_plan.json.tmp', '_queue_plan.json')
        print(f'{time.strftime("%H:%M")} UTC: all MCQ runs finished; added {[c["name"] for c in add]}', flush=True)
        break
    print(f'{time.strftime("%H:%M")} UTC: waiting on {len(left)} MCQ runs: {left}', flush=True)
    time.sleep(300)
