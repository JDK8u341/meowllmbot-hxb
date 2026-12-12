"""Mirrored evaluation with the unmodified Linux referee. Run from boomerang/."""
from pathlib import Path
from contextlib import nullcontext
import shutil
from concurrent.futures import ThreadPoolExecutor
import argparse, json, time, random, subprocess, os, tempfile, hashlib, collections, statistics
from statistics import mean

root=Path.cwd()
config=json.load(open('kit/config.json'))
flags=config['compile_flags']
def build(source,name):
    key=hashlib.sha256(Path(source).read_bytes()+Path('kit/dart.hpp').read_bytes()+repr(flags).encode()).hexdigest()[:12]
    dest=Path('build')/(name+'-'+key)
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        tmp=str(dest)+'.'+str(os.getpid())
        subprocess.run(['g++', *flags,'-Ikit',source,'-o',tmp],check=True)
        os.replace(tmp,dest)
    return dest.resolve()
def bot(which):
    if which in ['weak','mid','strong']:return build(f'kit/sparring/{which}.cpp',which)
    if which in {f'o{i}' for i in range(1,9)}:
        return build(f'bench/official{which[-1]}.cpp',which)
    return build(which,Path(which).stem)
def one(d):
    player,opp,ref,mapid,seed,us,replays=d
    with tempfile.TemporaryDirectory(prefix='jdref-') as td:
        programs=[player,opp]
        if us:programs.reverse()
        args=[ref,'--mode','0','--map',root/f'kit/maps/{mapid}.txt','--seed',str(seed),
              '--step-ms','10','--first-ms','1000','--match-cpu-ms','10000','--match-wall-ms','35000',
              '--mem-mb','512','--stack-mb','64','--result','result.json','--replay','replay.txt']
        for i,b in enumerate(programs):args += ['--bot',str(b),'--name','jd' if i==us else 'opponent']
        subprocess.run(args,cwd=td,check=True,timeout=48)
        st=json.load(open(Path(td)/'result.json'))
        s=st['seats'][us];other=st['seats'][1-us]
        lines=Path(td,'replay.txt').read_text()
        if replays:
            dest=Path(replays)/f'{mapid}_{seed}_{us}.txt'
            dest.write_text(lines)
        ev=[e.split() for e in lines.splitlines() if e.startswith('E ')]
        events=collections.Counter(('our_' if e[3]==str(us) else 'their_')+e[2] for e in ev)
        return dict(map=mapid,seed=seed,seat=us,score=0.5 if st['winner']<0 else float(st['winner']==us),
                    steps=st['steps'],first=round(s['first_cpu_ms'],3),maximum=s['max_step_ms'],p99=s['p99_step_ms'],
                    faults=s['faults'],opp_faults=other['faults'],ended=st['end_reason'],digest=st['digest'],events=events)
def summarize(rows):
    scores=[r['score'] for r in rows];n=len(scores)
    # Keep side pairs together for a rough sampling uncertainty.
    pairs=[mean(scores[i:i+2]) for i in range(0,n,2)]
    se=statistics.stdev(pairs)/len(pairs)**.5 if len(pairs)>1 else 0
    return dict(n=n,wdl=[scores.count(i) for i in (1,.5,0)],pct=round(100*mean(scores),2),
                se_pct=round(100*se,2),avg_steps=round(mean(r['steps'] for r in rows),1),
                max_ms=max(r['maximum'] for r in rows),p99_ms=max(r['p99'] for r in rows),
                faults=sum(len(r['faults']) for r in rows),opp_faults=sum(len(r['opp_faults']) for r in rows))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('player')
    parser.add_argument('foe',nargs='+')
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--seed',type=int,default=80341)
    parser.add_argument('--tag',default='run')
    parser.add_argument('--replays',action='store_true')
    parser.add_argument('--maps', nargs='+', choices=config['maps'],
                        help='Play only these maps, using the same seeds as a complete schedule')
    parser.add_argument('--stage', action='store_true',
                        help='Copy static executables to the local temporary filesystem before playing')
    args=parser.parse_args()
    if not 1<=args.workers<=20 or args.rounds<1:
        parser.error('Use 1–20 workers and at least one round')
    scratch = tempfile.TemporaryDirectory(prefix='jdbins-') if args.stage else nullcontext(None)
    with scratch as folder:
        run_series(args, folder)


def run_series(args, folder):
    def executable(path):
        if folder is None:
            return path
        dest = Path(folder) / path.name
        if not dest.exists():
            shutil.copy2(path, dest)
            if path.read_bytes() != dest.read_bytes():
                raise RuntimeError(f'Executable copy failed for {path.name}')
        return dest

    ref = executable(build('kit/arena.cpp', 'ref'))
    agent = executable(bot(args.player))
    for foe in args.foe:
        opp = executable(bot(foe))
        tag=args.tag+'-'+Path(foe).stem
        rep=Path('build')/tag if args.replays else None
        if rep:rep.mkdir(parents=True,exist_ok=True)
        rng=random.Random(args.seed)
        jobs = []
        selected = [m for m in config['maps'] if not args.maps or m in args.maps]
        for _ in range(args.rounds):
            for mapid in config['maps']:
                seed = rng.randrange(1, 2**31)
                if mapid in selected:
                    for seat in (0, 1):
                        jobs.append((agent, opp, ref, mapid, seed, seat, rep))
        print('Testing',agent.name,'vs',opp.name,len(jobs),flush=True)
        t=time.monotonic()
        with ThreadPoolExecutor(args.workers) as pool:
            rows=[]
            for r in pool.map(one,jobs):
                rows.append(r)
                if len(rows)%60==0:print(len(rows),round(time.monotonic()-t,1),summarize(rows),flush=True)
        bymap={m:summarize([r for r in rows if r['map']==m]) for m in selected}
        result=dict(tag=tag,staged=args.stage,source=agent.name,opponent=opp.name,seed=args.seed,summary=summarize(rows),bymap=bymap,rows=rows)
        Path('reports').mkdir(exist_ok=True)
        Path('reports',tag+'.json').write_text(json.dumps(result,indent=1))
        print(tag,round(time.monotonic()-t,2),result['summary'],[(k,v['pct']) for k,v in bymap.items()],flush=True)
if __name__=='__main__':main()
