"""Offline-only parameter sweep; run duel.cpp as parallel isolated processes."""
import argparse, concurrent.futures, itertools, subprocess, os, json
from pathlib import Path
from statistics import mean

def compile_pair(source, opponent, out, mirror=False):
    Path(out).parent.mkdir(exist_ok=True)
    extra=['-DJD_MIRROR'] if mirror else []
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Ikit',f'-DPLAYER_FILE="{source}"',
                    f'-DOPP_FILE="{opponent}"',*extra,'duel.cpp','-o',out],check=True)

def sweep(binary, cases, start, rounds, workers):
    inputs='\n'.join(f'{i} '+ ' '.join(map(str,p)) for i,p in enumerate(cases))+'\n'
    def shard(k):
        p=subprocess.run([str(binary),str(start),str(rounds),str(k),str(workers)],
                         input=inputs,text=True,stdout=subprocess.PIPE,check=True)
        return [[float(z) for z in line.split()] for line in p.stdout.splitlines()]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        rows=list(itertools.chain.from_iterable(pool.map(shard,range(workers))))
    return [[r[1:] for r in rows if int(r[0])==i] for i in range(len(cases))]

def summarize(a):
    score=mean(r[1] for r in a)
    bymap=[round(100*mean(r[1] for r in a if int(r[0])//2%6==m)) for m in range(6)]
    return round(100*score,1),bymap,round(mean(r[2] for r in a)),[round(mean(r[k] for r in a),2) for k in (5,6,7)]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('player')
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--seed',type=int,default=7722)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--cases')
    p.add_argument('--opp',nargs='+',default=['1','2'])
    p.add_argument('--tag',default='sweep')
    args=p.parse_args()
    cases=[(.35,.25,0,0,0,1,1),(.35,.25,0,0,0,0,0),(.35,.25,0,0,0,0,1),
           (0,0,0,0,0,1,0),(.72,.65,0,0,0,1,1),(1.,1.,0,0,0,1,1),
           (.65,.45,1.5,0,0,1,1),(.65,.45,3.,-1.,0,1,1),(.65,.45,5.,-1.,1.,1,1),
           (.7,.3,2.,-2.,2.,1,0),(1.3,.2,1.,-1.,0,1,1),(.65,.45,-2,1,0,1,1)]
    if args.cases: cases=json.load(open(args.cases))
    res=[[] for _ in cases]
    for j in args.opp:
        mirror=j.endswith('.cpp')
        opp=j if mirror else ('bench/official'+j+'.cpp' if j.isdigit() else 'kit/sparring/'+j+'.cpp')
        binary='build/'+args.tag+'-duel'+Path(j).stem
        compile_pair(args.player,opp,binary,mirror)
        scores=sweep(binary,cases,args.seed,args.rounds,args.workers)
        print('vs',j, [summarize(r)[0] for r in scores],flush=True)
        for i,row in enumerate(scores):res[i].extend(row)
    for i,row in enumerate(res):print(i,cases[i],*summarize(row))
    Path('reports').mkdir(exist_ok=True)
    Path('reports/'+args.tag+'.json').write_text(json.dumps(dict(cases=cases,rows=res)))
