"""Matched-question exact accuracy and repair transitions; operator-only, no model calls."""
import argparse
from collections import Counter
from decimal import Decimal,InvalidOperation
import json
import re


def load(path):
    rows={}
    with open(path) as stream:
        for line in stream:
            if line.strip():
                row=json.loads(line);rows[row.get('key') or row['video_path']+'::'+row['question']]=row
    return rows


def correct(row,prediction):
    gold=str(row['answer']).strip();prediction=str(prediction or '').strip()
    if row.get('answer_type')=='numeric':
        try:return Decimal(prediction.replace(',',''))==Decimal(gold.replace(',',''))
        except InvalidOperation:return False
    def choice(s):return s.strip(' *`().').casefold()
    return choice(prediction)==choice(gold)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('current');p.add_argument('baseline');a=p.parse_args()
    current,base=load(a.current),load(a.baseline);shared=sorted(current.keys()&base.keys())
    if not shared:raise SystemExit('No matched questions')
    for name,rows in [('current',current),('baseline',base)]:
        n=sum(correct(rows[k],rows[k].get('prediction')) for k in shared)
        print(f'{name}: {n}/{len(shared)} ({n/len(shared):.1%}) matched exact accuracy')
    transitions=Counter()
    for k in shared:
        row=current[k];attempts=row.get('candidate_predictions',[])
        if attempts:
            transitions[(correct(row,attempts[0]['prediction']),correct(row,row.get('prediction')))]+=1
    print('initial -> final correctness:',dict(transitions))
    print('evidence ratings:',dict(Counter(current[k].get('evidence_rating') for k in shared)))
    print('stop reasons:',dict(Counter(current[k].get('evidence_gate',{}).get('reason','accepted') for k in shared)))
    print('Exact matching only; this is not the LMMS numeric MRA metric.')
