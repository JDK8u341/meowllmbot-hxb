"""Summarize terminal events from *our own* mirrored referee replays."""
import argparse, math, statistics
from collections import Counter
from pathlib import Path

def rows(f):
    seat=int(f.stem.split('_')[-1])
    states=[];ev=[]
    for line in f.read_text().splitlines():
        if line.startswith('S '):states.append([list(map(int,p.split())) for p in line.split('|')[1:5]])
        if line.startswith('E '):
            z=line.split()
            ev.append((int(z[1]),z[2],int(z[3])))
        if line.startswith('END '):winner=int(line.split()[2])
    if winner<0:return None
    l=1-winner
    reason=states[-1][l][16]
    shots=[t for t,k,s in ev if k=='THROW' and s==winner]
    last=shots[-1] if shots else None
    hit=len(states)-2
    d=lambda t:math.dist(states[t][l][1:3],states[t][winner][1:3])/1000
    return {'won':winner==seat,'cause':reason,'last':last,'hit':hit,'d':d(last) if last!=None else -1,
            'delay':hit-last if last!=None else -1,
            'state':states[hit][l][6],'react':states[min(hit,(last or 0)+5)][l][6],
            'danger':d(hit),'hand':states[hit][l+2][0]}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tags',nargs='+');args=ap.parse_args()
    games=[rows(p) for tag in args.tags for p in Path('build',tag).glob('*.txt')]
    for win in [True,False]:
        a=[g for g in games if g and g['won']==win]
        print('win' if win else 'loss',len(a),'cause',Counter(g['cause'] for g in a))
        shots=[g for g in a if g['cause']==1 and g['last']!=None]
        if not shots:continue
        for key in ['delay','d','state','hand']:
            print(key,sorted(Counter(int(g[key]) if key!='delay' else min(12,g[key]) for g in shots).items()))
        print('window by delay',Counter((min(7,g['delay']),g['react']) for g in shots if g['delay']>=5).most_common(13))
