"""Compress local practice replays into inputs for samples.cpp. Only action traces are needed."""
import argparse, gzip, random
from pathlib import Path

def actions(path):
    rows=[]
    for line in path.read_text().splitlines():
        if line.startswith('MAPNAME '):arena=line.split()[1]
        if line.startswith('SEED '):seed=int(line.split()[1])
        if line.startswith('A '):
            a,b=line.split('|')[1:]
            rows.append(' '.join(a.split()[:5]+b.split()[:5]))
    data=f'{arena} {seed} {int(path.stem.split("_")[-1])} {len(rows)}\n'+'\n'.join(rows)+'\n'
    return data.encode('ascii')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('replays',nargs='+',type=Path,help='Local game directories created by evaluate.py --replays')
    ap.add_argument('--out',default='build/games.gz')
    args=ap.parse_args()
    games=sorted(p for d in args.replays for p in d.glob('*.txt'))
    random.Random(341).shuffle(games)
    with gzip.open(args.out,'wb',compresslevel=4) as stream:
        for p in games:stream.write(actions(p))
    print(args.out,len(games),'games',Path(args.out).stat().st_size,'bytes')
