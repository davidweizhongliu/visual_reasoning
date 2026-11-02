"""Point a checkout at a new site root: rewrites Della's absolute paths in the repository's text files (tracked or not ignored).

The launchers, configs and tool servers name absolute paths under one site root (Della: /scratch/gpfs/KARTHIKN/dl3533)
with a fixed layout below it, which setup_site.sh recreates on another machine:

    <root>/visual_reasoning      this repository (the clone must be at exactly this path)
    <root>/conda/envs/{dsh,sam3,d4rt}
    <root>/hf_cache              HF_HOME (SAM3, OpenD4RT and Whisper checkpoints, dataset downloads)
    <root>/dsh_home              DeepSeek CLI state
    <root>/pylibs/whisper        faster-whisper for the agent's own python3
    <root>/agent_python          the agent's python3 (Della: the Anaconda base Python)
    <root>/.uv/bin/uv

    python scripts/setup/relocate.py --root /data/me            # rewrite (prints each changed file)
    python scripts/setup/relocate.py --root /data/me --dry-run  # list only

Results, the research cache, models/ (submodules) and Markdown notes are left as they are: they record where past
runs happened. Rerunning with the same root changes nothing.
"""
import argparse
import subprocess
from pathlib import Path

DELLA_ROOT = '/scratch/gpfs/KARTHIKN/dl3533'
DELLA_AGENT_PYTHON = '/usr/licensed/anaconda3/2026.7.1/bin/python3'
SKIP = ('scripts/evaluation/results/', 'models/', 'scripts/setup/')   # setup/ names Della's paths on purpose


def tracked(repo):
    out = subprocess.run(['git', '-C', str(repo), 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                         capture_output=True, check=True).stdout
    return [name for name in out.decode().split('\0') if name]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', required=True, type=Path, help='new site root (absolute)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    root = args.root.resolve()
    if repo != root / 'visual_reasoning':
        parser.error(f'the repository must live at {root}/visual_reasoning (it is at {repo})')
    if str(root).startswith(DELLA_ROOT + '/'):
        parser.error(f'a root inside {DELLA_ROOT} would be rewritten twice on a rerun; pick another location')
    replacements = [(DELLA_AGENT_PYTHON, f'{root}/agent_python/bin/python3'), (DELLA_ROOT, str(root))]
    changed = 0
    for name in tracked(repo):
        if name.startswith(SKIP) or name.endswith('.md'):
            continue
        path = repo / name
        if path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        new = text
        for old, value in replacements:
            new = new.replace(old, value)
        if new != text:
            changed += 1
            print(name)
            if not args.dry_run:
                mode = path.stat().st_mode
                path.write_text(new)
                path.chmod(mode)
    print(f'{changed} files {"would change" if args.dry_run else "changed"} (root {root})')


if __name__ == '__main__':
    main()
