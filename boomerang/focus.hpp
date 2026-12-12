// Learned short-horizon targeting. Safety and route selection still have veto power.
struct Focus {
    Dense<TRACE,96> l0;
    Dense<96,96> l1;
    Dense<96,TARGETS> head;
    void load(){
        Weights src(
/*$FOCUS$*/
        );
        l0.init(src);l1.init(src);head.init(src);
        assert(src.index==src.buf.size());
    }
    void predict(const float* x,float* out)const{
        alignas(64) float p[96],q[96];
        l0.forward(x,p);l1.forward(p,q);head.forward(q,out,false);
    }
    Action adjust(const Board& b,const Memory& h,const Obs& o,const Features& f,int move,
                  Action base,const float* tune)const{
        const auto& p=o.me();const auto& q=o.p[1-o.seat];
        if(tune[4]==0||!canAct(p)||!q.vis||o.my_dart().st!=D_HAND||f.dist>7000)return base;
        if(base.act!=A_THROW&&(tune[5]>=1.f||base.act==A_MELEE||f.incoming.active))return base;
        auto shot=f.decode(b,o,move,25);
        if(shot.act!=A_THROW)return base;
        Tracking tracker;
        alignas(64) float x[TRACE],logit[TARGETS];
        XY motion=XY{float(shot.mx),float(shot.my)}.unit();
        XY z=Tracking::release(b,o,motion);
        tracker.encode(b,h,o,z,x);
        if(tracker.range>6750)return base;
        predict(x,logit);
        float best=-1;
        XY u{};
        for(int i=0;i<RAYS;i++){
            float val=1.f/(1.f+std::exp(-logit[i]));
            if(val<=best)continue;
            XY d=tracker.direction(i);
            XY end=z+d*max(350.f,tracker.range-270.f);
            i64 hx,hy;
            if(seg_wall(b.at(o.t+3),rnd(z.x),rnd(z.y),rnd(end.x),rnd(end.y),hx,hy)){
                float space=(XY{float(hx),float(hy)}-z).len();
                val*=clip(1.f-(tracker.range-space)/1400.f,.025f,1.f);
            }
            if(val>best){u=d;best=val;}
        }
        if(base.act==A_THROW&&best<tune[6])return f.decode(b,o,move,0);
        float threshold=tune[5];
        if(o.d[1-o.seat].st!=D_HAND)threshold+=tune[7];
        if(base.act!=A_THROW&&best<threshold)return base;
        if(base.act==A_THROW&&tune[4]<1.f){
            XY old=XY{float(base.ax),float(base.ay)}.unit();
            u=u*tune[4]+old*(1.f-tune[4]);
        }
        shot.ax=rnd(u.x*10000.f);shot.ay=rnd(u.y*10000.f);
        return shot;
    }
};
