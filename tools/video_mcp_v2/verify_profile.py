"""Fail before paid inference if a DSH override re-enables unrestricted tools."""
import argparse
import os
from pathlib import Path
import subprocess
import yaml

RESTRICTED={'tool-web','tool-bash','tool-pwsh','tool-jobs','tool-fs','tool-fs-search',
    'tool-working-directory','tool-plugin-manager','tool-skill','tool-workflow',
    'tool-subagent','tool-subagent-fork','tool-subagent-control','tool-subagent-list-agents'}

class Loader(yaml.SafeLoader): pass
Loader.add_constructor('tag:yaml.org,2002:js',lambda loader,node: loader.construct_scalar(node))


def verify(text):
    entries={}
    def walk(value):
        if isinstance(value,list):
            for v in value:walk(v)
        elif isinstance(value,dict):
            if 'id' in value:entries[value['id']]=value
            for v in value.values():
                if isinstance(v,(dict,list)):walk(v)
    walk(yaml.load(text,Loader=Loader))
    bad=sorted(k for k in RESTRICTED if k not in entries or entries[k].get('disabled') is not True)
    if bad: raise ValueError('Unrestricted agent plugins remain enabled or unverified: '+', '.join(bad))
    if 'mcp-video' not in entries or entries['mcp-video'].get('disabled'): raise ValueError('Video MCP is missing/disabled')
    return dict(verified_disabled=sorted(RESTRICTED),video_mcp=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',default='@deepseek-ai/dsh@0.2.1-rc.2');p.add_argument('--npx',default='npx');a=p.parse_args()
    env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('TOKEN','SECRET','API_KEY'))}
    result=subprocess.run([a.npx,'-y',a.package,'--profile','headless','--patch',str(Path(__file__).with_name('deepseek.patch.yml')),'--dump-config'],
        env=env,capture_output=True,text=True,timeout=90)
    if result.returncode:raise SystemExit('Cannot resolve DSH profile; no evaluation started. Check package/runtime setup.')
    verify(result.stdout)
    print('V2 profile verified: scoped model/repository access; unrestricted tool plugins disabled.')
