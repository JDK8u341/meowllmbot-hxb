"""Quantize each output row, check distortion, write an standalone player."""
import argparse, base64, hashlib, math, re
from pathlib import Path
import numpy as np

def quantize(p, layers, bits=8, equalize=False):
    pieces=[]
    rms=[]
    for i,(a,b) in enumerate(zip(layers,layers[1:])):
        w=p[f'{2*i}.weight'].astype('f')
        bias=p[f'{2*i}.bias'].astype('<f4')
        assert w.shape==(b,a) and np.isfinite(w).all() and np.isfinite(bias).all()
        columns=np.ones(a,dtype='<f4')
        if equalize and i==0:
            # A few input features have much larger learned weights. Give those
            # columns more range without losing resolution on all other inputs.
            columns=(np.abs(w).max(axis=0).clip(1e-8)**.8).astype('<f4')
            pieces.append(columns.tobytes())
            w=w/columns
        top=(1<<(bits-1))-1
        scale=(np.abs(w).max(axis=1).clip(1e-10)/top).astype('<f4')
        if bits==6:
            # Optimize the per-output clipping range before packing 4 weights per 3 bytes.
            scales=scale[:,None,None]*np.linspace(.83,1.005,16,dtype=np.float32)[None,:,None]
            q0=np.rint(w[:,None]/scales).clip(-top-1,top)
            best=np.mean(((w[:,None]-scales*q0)*columns)**2,axis=2).argmin(axis=1)
            scale=scales[np.arange(len(w)),best,0].astype('<f4')
        q=np.rint(w/scale[:,None]).clip(-top-1,top).astype(np.int8)
        rms.append(float(np.sqrt(np.mean(((q*scale[:,None]-w)*columns)**2)/np.mean((w*columns)**2))))
        encoded=q.T.copy()
        if bits==6:
            z=(encoded.reshape(-1,4)+32).astype(np.uint32)
            v=z[:,0]|z[:,1]<<6|z[:,2]<<12|z[:,3]<<18
            encoded=v.astype('<u4').view('u1').reshape(-1,4)[:,:3].copy()
        pieces.extend([scale.tobytes(),bias.tobytes(),encoded.tobytes()])
    assert max(rms)<(.07 if bits==6 else .03), rms
    return b''.join(pieces)

def encode(path,layers,bits=8,equalize=False):
    with np.load(path) as p:
        payload=quantize(p,layers,bits,equalize)
    assert len(payload)%4==0
    # Avoid trigraph diagnostics in the contest compiler.
    return base64.b85encode(payload).decode().replace('?',':')

def wrap(encoded):
    return '\n'.join('"'+encoded[i:i+160]+'"' for i in range(0,len(encoded),160))

def compact(text):
    """Pack 14 bits per CJK code point, with a single padding count prefix."""
    data=base64.b85decode(text.replace(':','?'))
    parts=[chr(0x4e00+(-8*len(data))%14)]
    bits=v=0
    for byte in data:
        v|=byte<<bits
        bits+=8
        if bits>=14:
            parts.append(chr(0x4e00+(v&16383)))
            bits-=14
            v>>=14
    if bits:parts.append(chr(0x4e00+v))
    return ''.join(parts)

def read(name):
    return Path(name+'.hpp').read_text(encoding='utf8').replace('#pragma once','')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('weights')
    ap.add_argument('-o',default='player.cpp')
    ap.add_argument('--compact',action='store_true',help='encode weights as 14-bit UTF-8 symbols')
    ap.add_argument('--trace',help='optional 47-direction prediction head')
    ap.add_argument('--island-policy',help='secondary policy for maps with over a third of tiles missing')
    ap.add_argument('--risk',help='optional movement risk model')
    ap.add_argument('--bits',type=int,choices=(6,8),default=8)
    ap.add_argument('--equalize',action='store_true',help='also store first-layer input scales')
    ap.add_argument('--params',nargs='+',type=float,default=[])
    ap.add_argument('--temperatures',nargs=2,type=float,metavar=('MOVE','ACT'),
                    help='movement and action sampling temperatures (zero for greedy)')
    ap.add_argument('--biases',nargs=3,type=float,metavar=('THROW','DASH','MELEE'),
                    help='logit offsets for the three action groups')
    ap.add_argument('--encoded',help='also emit weights for the offline in-process benchmark')
    a=ap.parse_args()
    values=a.params+(a.temperatures or [])+(a.biases or [])
    if len(a.params)>16 or not all(math.isfinite(x) and abs(x)<=np.finfo('f').max for x in values):
        ap.error('Expected up to 16 parameters and finite float32 values')
    if a.temperatures and min(a.temperatures)<0:
        ap.error('Temperatures must be nonnegative')
    encoded=encode(a.weights,[320,192,192,144,48],a.bits,a.equalize)
    if a.encoded:Path(a.encoded).write_bytes(encoded.encode('ascii'))
    def literal(s):return wrap(compact(s) if a.compact else s)
    cpp=read('policy').replace('#include "features.hpp"',read('features'))
    cpp=cpp.replace('#include "tactics.hpp"',read('tactics')).replace('/*$WEIGHTS$*/',literal(encoded))
    extended=a.compact or len(a.params)>12
    if extended:
        cpp=cpp.replace('#include "control.hpp"',read('control')).replace('#include "parry.hpp"',read('parry'))
    else:
        # Keep the original source and size for V3 builds.
        cpp=re.sub(r'^.*(?:#include "(?:adapt|control|parry)\.hpp"|MotionBook book;|Control control;|Parry parry;|act=parry.apply|act=control.run).*\n','',cpp,flags=re.M)
        cpp=re.sub(r'        if\(tune\[14\]>0\).*?\n        }\n','',cpp,flags=re.S)
    if not a.compact:
        cpp=re.sub(r'#ifdef JD_COMPACT\n.*?#endif\n','',cpp,flags=re.S)
    if a.trace:
        if extended:cpp=cpp.replace('#include "adapt.hpp"',read('adapt'))
        tracking=read('tracking').replace('#include "features.hpp"','')
        focus=read('focus').replace('/*$FOCUS$*/',literal(encode(a.trace,[192,96,96,48],a.bits,a.equalize)))
        cpp='#define JD_TRACE\n'+cpp.replace('#include "tracking.hpp"',tracking).replace('#include "focus.hpp"',focus)
    else:
        cpp=re.sub(r'#ifdef JD_TRACE\n.*?#endif\n','',cpp,flags=re.S)
    if a.risk:
        risk=read('risk').replace('#include "features.hpp"','')
        net=read('shelter').replace('/*$SHELTER$*/',literal(encode(a.risk,[240,112,112,48],a.bits,a.equalize)))
        cpp='#define JD_RISK\n'+cpp.replace('#include "risk.hpp"',risk).replace('#include "shelter.hpp"',net)
    else:
        cpp=re.sub(r'#ifdef JD_RISK\n.*?#endif\n','',cpp,flags=re.S)
    if a.equalize:cpp='#define JD_EQUALIZE\n'+cpp
    if a.compact:cpp='#define JD_COMPACT\n'+cpp
    if a.bits==6:cpp='#define JD_SIX\n'+cpp
    params=','.join(f'{x}f' for x in a.params)
    cpp=cpp.replace('float tune[16]={};','float tune[16]={'+params+'};')
    if a.temperatures:
        m,t=a.temperatures
        cpp=cpp.replace('float moveTemp=.35f, actTemp=.25f;',f'float moveTemp={m}f, actTemp={t}f;')
    if a.biases:
        s,d,m=a.biases
        cpp=cpp.replace('float shootBias=0, dashBias=0, meleeBias=0;',
                        f'float shootBias={s}f, dashBias={d}f, meleeBias={m}f;')
    if a.island_policy:
        if not a.compact or not a.trace or a.risk:
            ap.error('The island preset requires --compact and --trace without --risk')
        other=literal(encode(a.island_policy,[320,192,192,144,48],a.bits,a.equalize))
        route="""        const auto& cells=gi.M().c;
        if(!alternate && 3*std::count(cells.begin(),cells.end(),C_PIT)>int(cells.size())){
            // Lower variance on fragmented maps. Only one policy runs per game.
            alternate=
"""+other+""";
            moveTemp=.35f;actTemp=.25f;
            shootBias=1;dashBias=0;meleeBias=0;
            float preset[16]={0,0,0,0,1,1,0,0,0,0,0,0,6,3500,380,2};
            std::copy(preset,preset+16,tune);
        }
"""
        marker='        net.load(alternate);'
        assert cpp.count(marker)==1
        cpp=cpp.replace(marker,route+marker)
    if len(cpp)>262144 or len(cpp.encode())>1048576:
        ap.error(f'Generated player exceeds arena limits ({len(cpp)} characters)')
    Path(a.o).write_bytes(cpp.encode('utf-8'))
    print(a.o,len(cpp),'characters',hashlib.sha256(cpp.encode()).hexdigest())
if __name__=='__main__':main()
