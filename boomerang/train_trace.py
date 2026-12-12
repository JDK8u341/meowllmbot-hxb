"""Fit a separate aim model on held-out-by-game samples generated with samples.cpp."""
from pathlib import Path
import argparse, time
import numpy as np
import torch
from torch import nn

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='train.bin')
    ap.add_argument('--out',default='trace.npz')
    ap.add_argument('--validation',type=Path)
    ap.add_argument('--risk',action='store_true')
    ap.add_argument('--epochs',default=50,type=int)
    ap.add_argument('--seed',default=341,type=int)
    args=ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    width,dim=(112,240) if args.risk else (96,192)
    x=np.fromfile(args.data,dtype=np.float32).reshape(-1,dim+48)
    assert len(x)>5000 and np.isfinite(x).all()
    z=torch.from_numpy(x).cuda()
    if args.validation:
        vx=np.fromfile(args.validation,dtype=np.float32).reshape(-1,dim+48)
        assert len(vx)>0
        train=z
        test=torch.from_numpy(vx).cuda()
    else:
        cut=int(len(z)*.92)
        train=z[:cut]
        test=z[cut:]
    cut=len(train)
    net=nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,48)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.02,fused=True)
    bce=nn.BCEWithLogitsLoss()
    weights=torch.ones(48,device='cuda')
    if not args.risk:weights[-1]=.26
    print(len(z),'samples',flush=True)
    best=-10
    for epoch in range(1,args.epochs+1):
        for g in opt.param_groups:g['lr']=.00025+.0032*np.cos(np.pi*.5*epoch/args.epochs)**2
        t0=time.monotonic()
        for ids in torch.randperm(cut,device='cuda').split(4096):
            batch=train.index_select(0,ids)
            pred=net(batch[:,:dim])
            loss=nn.functional.binary_cross_entropy_with_logits(pred,batch[:,dim:],weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=net(test[:,:dim]);y=test[:,dim:]
            if args.risk:
                i=pred[:,:16].argmin(1)
                value=y.gather(1,i[:,None]).mean().item()
                base=y[:,:16].mean().item()
                logloss=bce(pred,y).item()
                score=-value-logloss*1.25
            else:
                i=pred[:,:47].argmax(1)
                value=y.gather(1,i[:,None]).mean().item()
                base=y[:,23].mean().item()
                logloss=bce(pred[:,:47],y[:,:47]).item()
                score=value-logloss*1.25
            if score>best:
                best=score
                np.savez(args.out,**{k:p.detach().cpu().numpy() for k,p in net.named_parameters()})
            if epoch%5==0 or epoch<=2:
                print(epoch,'t',round(time.monotonic()-t0,3),'val',round(logloss,5),'selected',round(value,4),'baseline',round(base,4),flush=True)
    print('Finished',best)
if __name__=='__main__':run()
