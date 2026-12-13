"""Screen full-precision policy snapshots against packaged, historical JDK8u341 versions.

Run from boomerang/. Opponents must be standalone copies of this project's bot.
Always confirm finalists in separate processes with evaluate.py.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from pack import encode
from sweep import compile_pair, sweep

def settings(weights):
    for move,act,limit,threshold in [(.35,.25,0,0),(.35,.25,3200,390),(.65,.5,3200,390)]:
        # Same settings as the v4 entry except for sampling and release.
        yield [move,act,0,0,0,1,1,weights,0,0,0,0,1,1,0,0,0,0,0,0,6,limit or 1,threshold,2]

def paired(rows,n):
    if sorted(int(x[0]) for x in rows)!=list(range(n*12)):
        raise ValueError('Incomplete mirrored schedule')
    vals=[x[1] for x in sorted(rows)]
    return [(a+b)/2 for a,b in zip(vals[::2],vals[1::2])]

def brief(samples):
    return round(mean(samples)*100,2),round(stdev(samples)*196/math.sqrt(len(samples)),2)

def run(args):
    root=Path('build',args.tag)
    root.mkdir(exist_ok=True,parents=True)
    out=Path('reports',args.tag)
    out.mkdir(exist_ok=True,parents=True)
    cases=[]
    for j,path in enumerate(args.weights):
        data=encode(path,[320,192,192,144,48],8,True)
        alt=root/f'p{j}.b85'
        alt.write_text(data,encoding='ascii')
        cases.extend(settings(str(alt)))
    samples=[[] for _ in cases]
    paths=[args.player,*args.foes,*args.weights]
    record=dict(files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
                cases=cases,seed=args.seed,rounds=args.rounds,results={})
    for j,foe in enumerate(args.foes):
        exe=root/f'pair{j}'
        compile_pair(args.player,foe,str(exe),True)
        rows=sweep(exe,cases,args.seed+j*163,args.rounds,args.workers)
        record['results'][foe]=rows
        per=[paired(x,args.rounds) for x in rows]
        for s,r in zip(samples,per):s.extend(r)
        print(foe,[brief(r)[0] for r in per],flush=True)
    record['overall']=[brief(s) for s in samples]
    (out/'screen.json').write_text(json.dumps(record))
    print('Pooled points (%) and approximate 95% margins',record['overall'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--player',default='player.cpp')
    ap.add_argument('--weights',nargs='+',required=True)
    ap.add_argument('--foes',nargs='+',required=True)
    ap.add_argument('--seed',type=int,default=21362512)
    ap.add_argument('--rounds',type=int,default=40)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--tag',default='league')
    a=ap.parse_args()
    if not a.tag.replace('-','').replace('_','').isalnum() or a.rounds<1 or a.workers<1:
        ap.error('Use a simple tag and positive rounds and workers')
    if len(set(a.foes))!=len(a.foes):
        ap.error('Use distinct opponents')
    run(a)
