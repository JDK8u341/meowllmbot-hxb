// Simulate simultaneous intersections in the official engine. Look for a
// collision close enough to recover possession before the opponent can.
struct Parry {
    int release=-9;
    Action move{},after{};
    Action apply(const Board& b,const Obs& o,const Features& f,const Safety& safety,Action a,i64 start){
        int us=o.seat,them=1-us,t=o.t;
        auto& p=o.me();auto& q=o.p[them];auto& e=o.d[them];
        if(t==0)release=-9;
        if(t==release+1&&p.st==S_THROW)return move;
        if(t<=release+5&&p.st==S_THROWN){
            if(o.my_dart().st==D_GROUND){
                auto go=Control::head(pos(o.my_dart())-f.me);
                if(Features::motionSafe(b,t,p,go))return go;
            }
            if(t==release+2)return after;
        }
        if(!canAct(p)||o.my_dart().st!=D_HAND||!q.vis||
           !(e.st==D_OUT||q.st==S_THROW)||!f.incoming.active||f.dist<2250||
           f.incoming.miss>2250||f.incoming.eta>5.8f)return a;
        Safety::World w[5];
        if(!safety.worlds(b,o,f,w))return a;
        const Game& base=w[0].game;
        if(base.d[them].st!=D_OUT)return a;
        float best=0;
        Action first{};
        XY dir0=vel(base.d[them]).unit();
        for(int i=0;i<9;i++){
            if(thread_cpu_100ns()-start>32000)break;
            auto m=Safety::movement(i==8?XY{}:dir0.rotate(dir(i*2)));
            Game g=base;
            Action cmd[2]{};
            cmd[us]=m;cmd[us].act=A_THROW;cmd[us].ax=1000;
            cmd[them]=w[0].other;
            g.step(cmd);
            if(g.over)continue;
            cmd[us]=m;
            g.step(cmd);
            if(g.over||g.d[us].st!=D_OUT||g.d[them].st!=D_OUT)continue;
            XY off=pos(g.d[them])-pos(g.d[us]);
            if(off.len()<645||off.len()>2180)continue;
            for(float ratio:{.3f,.6f,.9f,1.2f}){
                XY u=(off+dir0*(ratio*dart_step_len(g.cf,g.d[them]))).unit();
                i64 dx=rnd(10000*u.x),dy=rnd(10000*u.y);
                Game h=g;
                // The release tick doesn't move the new dart.
                scale_to(dx,dy,UNIT,h.d[us].vx,h.d[us].vy);
                auto follow=Safety::movement(u);
                cmd[us]=follow;
                h.step(cmd);
                if(h.over||h.p[us].n_clash<=g.p[us].n_clash||h.d[them].st!=D_GROUND||h.d[us].st==D_OUT)continue;
                float gap=(pos(h.d[us])-pos(h.p[us])).len();
                if(gap>996||b.pit(t+4,pos(h.p[us])))continue;
                float advantage=(pos(h.d[them])-pos(h.p[them])).len()-gap;
                if(advantage<1350)continue;
                float value=advantage-gap*2+(h.d[us].st==D_HAND?720:0);
                if(value>best){
                    best=value;first=m;first.act=A_THROW;first.ax=dx;first.ay=dy;
                    move=m;after=follow;
                }
            }
        }
        if(!first.act)return a;
        release=t;
        return first;
    }
};
