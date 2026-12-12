"""Quantize each output row, check distortion, write an ASCII-only standalone player."""
import argparse, base64, hashlib
from pathlib import Path
import numpy as np

def quantize(p):
    pieces=[]; rms=[]
    for i,(a,b) in enumerate([(320,192),(192,192),(192,144),(144,48)]):
        w=p[f'{2*i}.weight'].astype('f')
        bias=p[f'{2*i}.bias'].astype('<f4')
        assert w.shape==(b,a) and np.isfinite(w).all() and np.isfinite(bias).all()
        scale=(np.abs(w).max(axis=1).clip(1e-10)/127).astype('<f4')
        q=np.rint(w/scale[:,None]).clip(-127,127).astype(np.int8)
        rms.append(float(np.sqrt(np.mean((q*scale[:,None]-w)**2)/np.mean(w**2))))
        pieces.extend([scale.tobytes(),bias.tobytes(),q.T.copy().tobytes()])
    assert max(rms)<.03, rms
    return b''.join(pieces)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('weights')
    ap.add_argument('-o',default='player.cpp')
    a=ap.parse_args()
    payload=quantize(np.load(a.weights))
    # Avoid trigraph diagnostics in the contest compiler.
    encoded=base64.b85encode(payload).decode().replace('?',':')
    lines='\n'.join('"'+encoded[i:i+160]+'"' for i in range(0,len(encoded),160))
    h=Path('features.hpp').read_text(encoding='utf8').replace('#pragma once','')
    cpp=Path('policy.hpp').read_text(encoding='utf8').replace('#include "features.hpp"',h)
    if Path('tactics.hpp').exists():
        cpp=cpp.replace('#include "tactics.hpp"',Path('tactics.hpp').read_text(encoding='utf8'))
    cpp=cpp.replace('/*$WEIGHTS$*/',lines)
    assert len(cpp)<=262144 and len(cpp.encode())<=1048576
    Path(a.o).write_bytes(cpp.encode('utf-8'))
    print(a.o,len(cpp),'characters',hashlib.sha256(cpp.encode()).hexdigest())
if __name__=='__main__':main()
