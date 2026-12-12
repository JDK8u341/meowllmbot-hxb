"""Retrieve the pinned official engine and optional official evaluation opponents."""
import argparse, hashlib, io, json, time, zipfile, urllib.request
from pathlib import Path

API='https://arena.meowllm.top/api/rank/'
KIT_SHA='7cdefd173598ffcbdf6b68596e292f0cd558befe1121d8eb5a9c4d4c37237046'
BOTS={
    'astra-t':'329fe1232adf378cea4ae991a6c13946bb97ae04753daf3b315b557a115c460f',
    'astra':'3c45aebb010d6adc49175af869729411320be657bdf1ffc8b9a1da1b85371920',
    'carbon-t':'6c2a678d51231bc14ce056727d1922e62c3d82ffb4405448e773b646b8d93e66',
    'fable':'b82ee3d1b2e11488736874a5895e1046024d5e20f3713b39fed1d4570069372f',
}
EXTRA={
    'opus':'f5c965f9f6aff0359a18a1d4ce3edf5e713ca74d57c425dc80a96a5ab332878f',
    'sol-t':'b1c16b63802039a1459d296044cf80277ef51a4b6dd126e7444774e3cc1d2134',
    'glm-t':'8c32cb5cb6f1d98b6b136754d1678c77d36c11b0b91c76f501acb009135208dc',
    'hydrogen':'a751de0953b326ff97798a6ca6a7730058618a45c7054bf7197f0dd103d3adb7',
}

def get(path):
    req=urllib.request.Request(API+path,headers={'User-Agent':'jd341-arena/1'})
    with urllib.request.urlopen(req,timeout=60) as f:
        return f.read()

def verify(data,sha):
    if hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError('Official files differ from this experiment. Review the version before updating hashes.')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--official',action='store_true')
    parser.add_argument('--extended',action='store_true',help='download all eight evaluation opponents')
    args=parser.parse_args()
    arc=Path('kit.zip')
    data=arc.read_bytes() if arc.exists() else get('games/boomerang-1v1/kit.zip')
    verify(data,KIT_SHA)
    if not arc.exists():arc.write_bytes(data)
    kit=Path('kit')
    kit.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for item in z.infolist():
            if item.is_dir():continue
            path=kit/item.filename
            if not path.resolve().is_relative_to(kit.resolve()):raise ValueError(path)
            path.parent.mkdir(exist_ok=True,parents=True)
            if path.exists():
                if path.read_bytes()!=z.read(item) and item.filename!='player.cpp':
                    raise ValueError(f'Local changes in {path}')
            else:path.write_bytes(z.read(item))
    if args.official or args.extended:
        bots=BOTS|EXTRA if args.extended else BOTS
        Path('bench').mkdir(exist_ok=True)
        for i,(key,sha) in enumerate(bots.items(),1):
            path=Path(f'bench/official{i}.cpp')
            if path.exists():verify(path.read_bytes(),sha);continue
            time.sleep(.9)
            body=json.loads(get(f'submissions/v:official:{key}/source?game=boomerang-1v1'))
            src=body['source'].encode()
            verify(src,sha);path.write_bytes(src)
    print('Verified local development kit'+(' and official opponents' if args.official or args.extended else ''))
if __name__=='__main__':main()
