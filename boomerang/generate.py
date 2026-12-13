"""Create a training sample with varied self-play and local game replays."""
from pathlib import Path
import argparse, subprocess, concurrent.futures, gzip, shutil

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('weights',nargs='+',type=Path)
    ap.add_argument('--player',type=Path,default=Path('player.cpp'),help='packaged player providing the inference code')
    ap.add_argument('--games',default=8000,type=int)
    ap.add_argument('--workers',default=5,type=int)
    ap.add_argument('--seed',default=92467,type=int)
    ap.add_argument('--output',default='build/self.gz',type=Path)
    ap.add_argument('--competitive',action='store_true',help='Use a v4-compatible player with blocking and recovery enabled')
    args=ap.parse_args()
    if args.workers<1 or args.games<1:
        ap.error('Use at least one worker and one game')
    args.workers=min(args.workers,args.games)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    Path('build').mkdir(exist_ok=True)
    subprocess.run(['g++','-std=c++17','-Ikit','-O3','-march=native',*(['-DJD_COMPETITIVE'] if args.competitive else []),
                    f'-DPLAYER_FILE="{args.player.resolve(strict=True)}"','generate.cpp','-o','build/generate'],check=True)
    def shard(i):
        cmd=['build/generate',str(i),str(args.workers),str(args.games),str(args.seed),*map(str,args.weights)]
        tmp=Path(str(args.output)+'.part'+str(i))
        with tmp.open('wb') as out:
            p=subprocess.Popen(cmd,stdout=subprocess.PIPE)
            with gzip.GzipFile(fileobj=out,mode='wb',compresslevel=2) as dest:
                shutil.copyfileobj(p.stdout,dest)
            if p.wait():raise RuntimeError('Game generation failed')
        return tmp
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        chunks=list(pool.map(shard,range(args.workers)))
    with args.output.open('wb') as out:
        for p in chunks:
            with p.open('rb') as f:shutil.copyfileobj(f,out)
            p.unlink()
    print(args.games,args.output,args.output.stat().st_size)
if __name__=='__main__':main()
