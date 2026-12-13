"""On-policy symmetric self-play. Only the value network gets the extra 64 features."""
import argparse, ctypes as C, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

def options():
    ap = argparse.ArgumentParser()
    for name, default in dict(seed=341, games=1024, threads=8, iters=12000,
            horizon=64, mb=8192, epochs=3, save=100, gamma=.997,
            lam=.96, lr=.00048, ent=.004, mix=.45, decay=4500, shape=.9,
            resume='', out='check', log=10, hours=3.0, variety=0, league='', init_actor='',
            rotate_slots=0, rotate_every=100, rival_scale=1.).items():
        ap.add_argument('--'+name, type=type(default), default=default)
    return ap.parse_args()

F,V,M,A = 320,64,16,32
D=F+V+M+A

def model(widths, gain):
    layers=[]
    for x,y in zip(widths,widths[1:]):
        lin=nn.Linear(x,y)
        nn.init.orthogonal_(lin.weight,1.55)
        nn.init.zeros_(lin.bias)
        layers.extend([lin,nn.SiLU()])
    nn.init.orthogonal_(lin.weight,gain)
    return nn.Sequential(*layers[:-1])

def save_npz(actor, path):
    w={}
    for n,p in actor.named_parameters(): w[n]=p.detach().cpu().numpy()
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**w);os.replace(tmp,path)

def run(args):
    start=time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    device='cuda'
    print(args,torch.__version__,torch.cuda.get_device_name(),flush=True)
    out=Path(args.out);out.mkdir(exist_ok=True)
    lib=C.CDLL('./env.so')
    lib.init_env.argtypes=[C.c_int,C.c_int,C.c_int,C.c_float,C.c_void_p,C.c_int]
    lib.rollout.argtypes=[C.c_void_p]*4+[C.c_float]*2
    lib.rollout.restype=None
    B=args.games*2; T=args.horizon; N=B*T
    assert N%args.mb==0
    pc=torch.empty((B,D),pin_memory=True)
    pa=torch.empty((B,2),dtype=torch.int32,pin_memory=True)
    pr=torch.empty((T,B,2),pin_memory=True)
    stats=np.zeros(lib.stat_count(),np.float32)
    if len(stats)!=23:raise ValueError('Recompile env.so with the current headers')
    assert lib.init_env(args.games,args.threads,args.seed,args.mix,pc.data_ptr(),args.variety)==D
    learn=torch.arange(N,device=device)
    if args.variety:
        assert args.games%4==0
        # Matches train against varied rivals. Keep the sampled actions of learning seats only.
        learn=learn.view(-1,8)[:,[0,3,4,6,7]].flatten()
        assert learn.numel()%args.mb==0
    league=None
    if args.league:
        if not args.variety:raise ValueError('--league requires --variety 1')
        from league import League
        league=League(args.league,args.games,device,args.rival_scale)
    if not 0<=args.rotate_slots<=(league.n if league else 0) or args.rotate_every<=0:
        raise ValueError('Check rotation settings and league size')
    actor=model([F,192,192,144,M+A],.03).to(device)
    critic=model([F+V,256,256,192,1],.5).to(device)
    pars=list(actor.parameters())+list(critic.parameters())
    opt=torch.optim.AdamW(pars,lr=args.lr,eps=1e-5,weight_decay=.01,fused=True)
    first=0
    if args.resume:
        ck=torch.load(args.resume,map_location=device,weights_only=False)
        actor.load_state_dict(ck['actor']);critic.load_state_dict(ck['critic'])
        opt.load_state_dict(ck['opt']);first=ck['i']
    if args.init_actor:
        if args.resume:raise ValueError('Use --init_actor to start fresh or --resume to continue')
        with np.load(args.init_actor,allow_pickle=False) as data:
            actor.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    def save(i):
        torch.save({'actor':actor.state_dict(),'critic':critic.state_dict(),'opt':opt.state_dict(),'i':i},
                    out/'work.tmp')
        os.replace(out/'work.tmp',out/'last.pt')
        save_npz(actor,out/f'policy{i:06d}.npz')
        save_npz(actor,out/'current.npz')
    x=torch.empty((T,B,D),device=device)
    actions=torch.empty((T,B,2),device=device,dtype=torch.int32)
    logp=torch.empty((T,B),device=device)
    val=torch.empty((T+1,B),device=device)
    adv=torch.empty((T,B),device=device)
    rd=torch.empty_like(pr,device=device)
    px=torch.empty((B,D),device=device)
    rows=torch.arange(B,device=device)
    def policy(net,z,opponents=None):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            logits=net(z[:,:F]).float()+z[:,F+V:]
        if opponents is not None:opponents.replace(z,logits)
        return logits[:,:M],logits[:,M:]
    def value(z):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            return critic(z[:,:F+V]).float().squeeze(-1)

    # A move affects play only on free walking / throw frames. Mask all forced logits.
    def combine(m,a,idx):
        return a.gather(1,idx[:,1:]).squeeze(1)+m.gather(1,idx[:,:1]).squeeze(1)*((idx[:,1]==0)|(idx[:,1]>=19))

    @torch.no_grad()
    def sample():
        m,a=policy(actor,px,league)
        lp1=m.log_softmax(-1);lp2=a.log_softmax(-1)
        noise=torch.empty((B,M+A),device=device).exponential_().log_()
        idx=torch.stack(((m-noise[:,:M]).argmax(-1),(a-noise[:,M:]).argmax(-1)),dim=1)
        return idx.int(),combine(lp1,lp2,idx),value(px)

    @torch.no_grad()
    def gae():
        v=torch.zeros(B,device=device)
        for t in range(T-1,-1,-1):
            cont=args.gamma*(1-rd[t,:,1])
            delta=rd[t,:,0]+cont*val[t+1]-val[t]
            v=delta+cont*args.lam*v
            adv[t].copy_(v)
    def capture(fn):
        g=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3): fn()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(g):
            y=fn()
        return g,y
    px.copy_(pc)
    gs,(acts,lp,vv)=capture(sample)
    rd.zero_();val.zero_()
    gg,_=capture(gae)
    t0=time.monotonic(); nsteps=0
    print('ready',t0-start,flush=True)


    for i in range(first+1,args.iters+1):
        decay=max(0.,1.-i/args.decay)
        eta=args.lr*max(.24,.25+.75*decay)*min(1.,.3+i/45)
        for pg in opt.param_groups: pg['lr']=eta
        ec=args.ent*(.35+.65*decay)
        mix=args.mix*(.4+.6*decay)
        scale=args.shape*(.25+.75*decay)
        with torch.no_grad():
            for t in range(T):
                px.copy_(pc,non_blocking=True)
                gs.replay()
                actions[t].copy_(acts);logp[t].copy_(lp);val[t].copy_(vv)
                x[t].copy_(px)
                pa.copy_(acts)
                lib.rollout(pa.data_ptr(),pc.data_ptr(),pr[t].data_ptr(),stats.ctypes.data,scale,mix)
            rd.copy_(pr,non_blocking=True)
            px.copy_(pc,non_blocking=True)
            val[-1].copy_(value(px))
            gg.replay()
            targets=(adv+val[:-1]).reshape(N)
            chosen=adv.reshape(N)[learn]
            norm=((adv-chosen.mean())/chosen.std().clamp_min(.08)).reshape(N)
            xf=x.view(N,D);idxf=actions.view(N,2).long();old=logp.view(N)
        metrics=[]
        for _ in range(args.epochs):
            for ids in learn[torch.randperm(learn.numel(),device=device)].split(args.mb):
                z=xf.index_select(0,ids)
                idx=idxf.index_select(0,ids)
                m,a=policy(actor,z)
                m=m.log_softmax(-1);a=a.log_softmax(-1)
                l=combine(m,a,idx)
                ent_a=-(a*a.exp()).sum(-1).mean()
                ent_m=-(m*m.exp()).sum(-1).mean()
                lratio=l-old[ids]
                ratio=lratio.exp()
                ad=norm[ids]
                pl=-torch.minimum(ratio*ad,ratio.clamp(.82,1.18)*ad).mean()
                vl=(value(z)-targets[ids]).square().mean()
                loss=pl+.7*vl-ec*(ent_a+.62*ent_m)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn=nn.utils.clip_grad_norm_(pars,.85)
                opt.step()
                with torch.no_grad():
                    metrics.append(torch.stack((pl,vl,ent_a,ent_m,((ratio-1)-lratio).mean(),gn)))
        nsteps+=N
        if i%args.log==0 or i<=first+3:
            met=torch.stack(metrics).mean(0).tolist()
            now=time.monotonic()
            completed=max(1.,stats[0])
            obj=dict(i=i,steps=i*N,rate=round(nsteps/(now-t0)),vs_rivals=stats[19]/max(1.,stats[20]),
                     vs_official=stats[21]/max(1.,stats[22]),official_games=stats[22],avglen=stats[1]/completed,
                     w=stats[2]/completed,draw=1-(stats[2]+stats[3])/completed,
                     dart=stats[4]/completed,slash=stats[5]/completed,fall=stats[7]/completed,
                     block=stats[8]/completed,clash=stats[9]*.5/completed,kick=stats[15]/completed,
                     throws=stats[17]/completed,dashes=stats[13]/completed,
                     pi=met[0],vf=met[1],ha=met[2],hm=met[3],kl=met[4],grad=met[5],lr=eta,
                     explained=1.-adv.var().item()/max(targets.var().item(),1e-5))
            print(json.dumps({k:round(float(v),5) for k,v in obj.items()}),flush=True)
            t0=now;stats.fill(0);nsteps=0
            if not np.isfinite(met).all(): raise ValueError('diverged')
        if args.rotate_slots and i%args.rotate_every==0:
            slot=(i//args.rotate_every-1)%args.rotate_slots
            league.snapshot(slot,actor)
        if i%args.save==0 or i in (5,25,50) or i==args.iters:save(i)
        if (out/'halt').exists() or time.monotonic()-start>args.hours*3600:
            save(i);break
    print('Done',i,flush=True)
if __name__=='__main__':run(options())
