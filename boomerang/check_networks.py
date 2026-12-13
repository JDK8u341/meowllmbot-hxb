"""Test C++ inference and the 6/8-bit weight formats using deterministic synthetic data."""
from pathlib import Path
import argparse
import subprocess
import sys
import tempfile
import numpy as np
from pack import quantize

CONFIGS = {
    'policy':(320,192,192,144,48),
    'trace':(192,96,96,48),
    'risk':(240,112,112,48)
}
HARNESS = r'''
#define DART_NO_MAIN
#include "packaged.cpp"
int main(){
    jd::Pilot model;
    if(model.moveTemp!=.2f||model.actTemp!=.5f||model.shootBias!=-.5f||
       model.dashBias!=2||model.meleeBias!=0||model.tune[4]!=1.f)return 2;
    model.net.load();
#ifdef JD_TRACE
    model.focus.load();
#endif
#ifdef JD_RISK
    model.shelter.load();
#endif
    float x[jd::F],z[jd::MASK];
    auto emit=[&](){std::cout.write((const char*)z,sizeof(z));};
    while(std::cin.read((char*)x,sizeof(x))){
        model.net.predict(x,z);
        emit();
#ifdef JD_TRACE
        model.focus.predict(x,z);
        emit();
#endif
#ifdef JD_RISK
        float a[jd::RW],b[jd::RW];
        model.shelter.l0.forward(x,a);
        model.shelter.l1.forward(a,b);
        model.shelter.head.forward(b,z,false);
        emit();
#endif
    }
}
'''

def infer(x,params,widths,bits,equalize):
    payload=quantize(params,widths,bits,equalize)
    off=0
    v=x[:,:widths[0]]
    if equalize:
        v=v*np.frombuffer(payload,dtype='<f4',count=widths[0])
        off+=widths[0]*4
    for i,(n,m) in enumerate(zip(widths,widths[1:])):
        scale,bias=np.frombuffer(payload,dtype='<f4',count=2*m,offset=off).reshape(2,m)
        off+=8*m
        size=n*m*bits//8
        buf=payload[off:off+size]
        off+=size
        if bits==8:
            q=np.frombuffer(buf,dtype='i1')
        else:
            # Independent bit unpacker for the little-endian six-bit stream.
            binary=np.unpackbits(np.frombuffer(buf,dtype='u1'),bitorder='little')
            q=binary.reshape(-1,6).astype(np.int32) @ (1<<np.arange(6))-32
        w=q.astype('f').reshape(n,m)*scale
        v=v @ w+bias
        if i<len(widths)-2:v=v/(1+np.exp(-v))
    assert off==len(payload)
    return v

def run(root,bits,equalize,compact=False):
    rng=np.random.default_rng(1000+bits)
    x=rng.standard_normal((16,320)).astype('f')
    models=['policy','trace']+(['risk'] if bits==6 or compact else [])
    cpp=root/'packaged.cpp'
    command=[sys.executable,'pack.py',str(root/'policy.npz'),'--bits',str(bits),'-o',str(cpp)]
    command.extend('--temperatures .2 .5 --biases -.5 2 0 --params 0 0 0 6 1'.split())
    if compact:command.append('--compact')
    if equalize:command.append('--equalize')
    expected=[]
    for name in models:
        dims=CONFIGS[name]
        data={}
        for i,(a,b) in enumerate(zip(dims,dims[1:])):
            data[f'{2*i}.weight']=(rng.standard_normal((b,a))/np.sqrt(a)).astype('f')
            data[f'{2*i}.bias']=(rng.standard_normal(b)*.05).astype('f')
        path=root/(name+'.npz')
        np.savez(path,**data)
        if name!='policy':command.extend(['--'+name,str(path)])
        expected.append(infer(x,data,dims,bits,equalize))
    subprocess.run(command,check=True)
    runner=root/'check.cpp'
    runner.write_text(HARNESS)
    exe=root/'check'
    subprocess.run(['g++','-Ikit','-std=c++17','-O2',str(runner),'-o',str(exe)],check=True)
    raw=subprocess.run([str(exe)],input=x.tobytes(),capture_output=True,check=True)
    result=np.frombuffer(raw.stdout,dtype='f').reshape(len(x),len(models),48)
    ref=np.stack(expected,axis=1)
    np.testing.assert_allclose(result,ref,rtol=.0001,atol=.00001)
    print(bits,'bits, compact',compact,'equalization',equalize,'maximum logit error',float(abs(result-ref).max()))

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='jdk-nets-') as temp:
        for bits in [8,6]:
            for equalize in (False,True):run(Path(temp),bits,equalize)
            run(Path(temp),bits,True,True)
