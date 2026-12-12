"""Quantize each output row, check distortion, write an ASCII-only standalone player."""
import argparse, base64, hashlib, math
from pathlib import Path
import numpy as np

def quantize(p, layers):
    pieces=[]
    rms=[]
    for i,(a,b) in enumerate(zip(layers,layers[1:])):
        w=p[f'{2*i}.weight'].astype('f')
        bias=p[f'{2*i}.bias'].astype('<f4')
        assert w.shape==(b,a) and np.isfinite(w).all() and np.isfinite(bias).all()
        scale=(np.abs(w).max(axis=1).clip(1e-10)/127).astype('<f4')
        q=np.rint(w/scale[:,None]).clip(-127,127).astype(np.int8)
        rms.append(float(np.sqrt(np.mean((q*scale[:,None]-w)**2)/np.mean(w**2))))
        pieces.extend([scale.tobytes(),bias.tobytes(),q.T.copy().tobytes()])
    assert max(rms)<.03, rms
    return b''.join(pieces)

def encode(path,layers):
    with np.load(path) as p:
        payload=quantize(p,layers)
    assert len(payload)%4==0
    # Avoid trigraph diagnostics in the contest compiler.
    return base64.b85encode(payload).decode().replace('?',':')

def wrap(encoded):
    return '\n'.join('"'+encoded[i:i+160]+'"' for i in range(0,len(encoded),160))

def read(name):
    return Path(name+'.hpp').read_text(encoding='utf8').replace('#pragma once','')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('weights')
    ap.add_argument('-o',default='player.cpp')
    ap.add_argument('--trace',help='optional 47-direction prediction head')
    ap.add_argument('--params',nargs='+',type=float,default=[])
    ap.add_argument('--encoded',help='also emit weights for the offline in-process benchmark')
    a=ap.parse_args()
    assert len(a.params)<=16 and all(math.isfinite(x) for x in a.params)
    encoded=encode(a.weights,[320,192,192,144,48])
    if a.encoded:Path(a.encoded).write_bytes(encoded.encode('ascii'))
    cpp=read('policy').replace('#include "features.hpp"',read('features'))
    cpp=cpp.replace('#include "tactics.hpp"',read('tactics')).replace('/*$WEIGHTS$*/',wrap(encoded))
    if a.trace:
        tracking=read('tracking').replace('#include "features.hpp"','')
        focus=read('focus').replace('/*$FOCUS$*/',wrap(encode(a.trace,[192,96,96,48])))
        cpp='#define JD_TRACE\n'+cpp.replace('#include "tracking.hpp"',tracking).replace('#include "focus.hpp"',focus)
    else:
        import re
        cpp=re.sub(r'#ifdef JD_TRACE\n.*?#endif\n','',cpp,flags=re.S)
    params=','.join(f'{x}f' for x in a.params)
    cpp=cpp.replace('float tune[16]={};','float tune[16]={'+params+'};')
    assert len(cpp)<=262144 and len(cpp.encode())<=1048576, len(cpp)
    Path(a.o).write_bytes(cpp.encode('utf-8'))
    print(a.o,len(cpp),'characters',hashlib.sha256(cpp.encode()).hexdigest())
if __name__=='__main__':main()
