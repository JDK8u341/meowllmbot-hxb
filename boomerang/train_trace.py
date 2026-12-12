"""Fit a separate aim model on held-out-by-game samples generated with samples.cpp."""
from pathlib import Path
import argparse, time, subprocess, random
import numpy as np
import torch
from torch import nn

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='train.bin')
    ap.add_argument('--out',default='trace.npz')
    ap.add_argument('--epochs',default=50,type=int)
    ap.add_argument('--seed',default=341,type=int)
    args=ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    x=np.fromfile(args.data,dtype=np.float32).reshape(-1,240)
    assert len(x)>5000 and np.isfinite(x).all()
    z=torch.from_numpy(x).cuda()
    # traces.py shuffles whole games. Reserve the end for validation.
    cut=int(len(z)*.92)
    train=z[:cut]
    test=z[cut:]
    net=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,48)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.02,fused=True)
    bce=nn.BCEWithLogitsLoss()
    weights=torch.ones(48,device='cuda')
    weights[-1]=.26
    print(len(z),'samples',flush=True)
    best=-10
    for epoch in range(1,args.epochs+1):
        for g in opt.param_groups:g['lr']=.00025+.0032*np.cos(np.pi*.5*epoch/args.epochs)**2
        t0=time.monotonic()
        for ids in torch.randperm(cut,device='cuda').split(4096):
            batch=train.index_select(0,ids)
            pred=net(batch[:,:192])
            loss=nn.functional.binary_cross_entropy_with_logits(pred,batch[:,192:],weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=net(test[:,:192]);y=test[:,192:]
            i=pred[:,:47].argmax(1)
            value=y.gather(1,i[:,None]).mean().item()
            base=y[:,23].mean().item()
            logloss=bce(pred[:,:47],y[:,:47]).item()
            score=value-logloss*1.25
            if score>best:
                best=score
                np.savez(args.out,**{k:p.detach().cpu().numpy() for k,p in net.named_parameters()})
            if epoch%5==0 or epoch<=2:
                print(epoch,'t',round(time.monotonic()-t0,3),'val',round(logloss,5),'ray',round(value,4),'center',round(base,4),flush=True)
    print('Finished',best)
if __name__=='__main__':run()
