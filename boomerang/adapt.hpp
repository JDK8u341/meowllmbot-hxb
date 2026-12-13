// Match short segments of this opponent's visible motion to the current
// situation. Only completed segments from this game may vote on a shot.
struct MotionBook {
    struct Key{
        XY axis,enemy,velocity,trend,ours;
        float dist,angle;
        int streak;
        bool armed;
        XY local(XY v)const{return {axis.dot(v),axis.cross(v)};}
    };
    Key history[800]{};
    void update(const Memory& mem,const Obs& o,const Features& f){
        int t=o.t;
        if(t>=800)return;
        auto& k=history[t];
        const auto& q=o.p[1-o.seat];
        k.streak=q.vis?(t?history[t-1].streak+1:1):0;
        k.enemy=f.them;k.axis=f.axis;
        k.velocity=k.local(vel(q))*.004f;
        k.trend=k.local(f.them-mem.rec[(t-min(t,4))&15].them)*.001f;
        k.ours=k.local(vel(o.me()))*.004f;
        k.dist=f.dist;k.armed=o.d[1-o.seat].st==D_HAND;
        k.angle=k.local(f.them-mem.rec[(t-min(t,7))&15].us).unit().y;
    }
    Action refine(const Board& b,const Obs& o,const Features& f,Action a,float strength)const{
        const int t=o.t;
        if(t<24||t>=800||f.dist>5400||f.dist<1000)return a;
        bool propose=a.act!=A_THROW;
        Action fallback=a;
        float cutoff=strength*.001f;
        if(propose){
            if(strength<100||o.my_dart().st!=D_HAND||!canAct(o.me())||a.act!=A_NONE||
               f.dist>3850||f.incoming.active||o.t%2||b.life(t,f.me)<9)return a;
            a.act=A_THROW;
            if(!Features::motionSafe(b,t,o.me(),a))return fallback;
            XY dirn=(f.target-f.me).unit();
            a.ax=rnd(dirn.x*10000);a.ay=rnd(dirn.y*10000);
        }
        if(strength>=100)strength=8;
        auto& k=history[t];auto& q=o.p[1-o.seat];
        if(k.streak<5||q.st!=S_FREE)return fallback;
        struct Match{float weight,sign;int time;};
        Match matches[20]{};
        int lowest=0;
        for(int i=5;i+12<=t;i++){
            auto& r=history[i];
            if(history[i+12].streak<17||std::abs(r.dist-k.dist)>3100)continue;
            for(float sign:{1.f,-1.f}){
                auto error=[&](XY u,XY v){return (u-XY{v.x,v.y*sign}).len2();};
                float d=error(k.velocity,r.velocity)*1.2f+error(k.trend,r.trend)
                       +error(k.ours,r.ours)*.22f+std::abs(k.dist-r.dist)*.001f
                       +std::abs(k.angle-sign*r.angle)*1.8f+(k.armed!=r.armed)*1.25f;
                float w=1.f/(1.f+d);
                w=w*w*w;
                if(w<=matches[lowest].weight)continue;
                matches[lowest]={w,sign,i};
                for(int j=0;j<20;j++)if(matches[j].weight<matches[lowest].weight)lowest=j;
            }
        }
        XY initial=XY{float(a.ax),float(a.ay)}.unit();
        XY origin=Tracking::release(b,o,XY{float(a.mx),float(a.my)}.unit());
        XY paths[20][9];
        float sum=0;
        for(int j=0;j<20;j++){
            auto& m=matches[j];
            if(!m.time)continue;
            sum+=m.weight;
            auto& r=history[m.time];
            for(int h=2;h<=8;h++){
                XY diff=r.local(history[m.time+4+h].enemy-r.enemy);
                diff.y*=m.sign;
                paths[j][h]=k.enemy-origin+k.axis.rotate(diff);
            }
        }
        if(sum<.04f)return fallback;
        float best=-1,confidence=0;
        XY result=initial;
        for(int i=-18;i<=18;i++){
            float angle=i*.06f;
            XY u=initial.rotate({std::cos(angle),std::sin(angle)});
            float score=(sum+.35f)/strength*std::exp(-angle*angle*5.f);
            float fit[20]{};
            XY start{};
            bool done=false;
            for(int h=2;h<8&&!done;h++){
                XY end=start+u*float(900-50*(h-2));
                i64 hx,hy;
                done=seg_wall(b.at(t+h),rnd(origin.x+start.x),rnd(origin.y+start.y),
                              rnd(origin.x+end.x),rnd(origin.y+end.y),hx,hy);
                if(done)end=XY{float(hx),float(hy)}-origin;
                for(int j=0;j<20;j++){
                    if(!matches[j].time)continue;
                    XY v=paths[j][h]-start,d=paths[j][h+1]-end-v;
                    float dist=(v+d*clip(-v.dot(d)/max(1.f,d.len2()),0,1)).len();
                    if(propose)fit[j]=max(fit[j],clip((770-dist)/200,0,1)*clip(1-.35f*(h-4),0,1));
                    score+=matches[j].weight*clip((870-dist)/440,0,1)*clip(1-.28f*(h-4),.12f,1);
                }
                start=end;
            }
            if(score>best){
                best=score;result=u;
                if(propose){
                    confidence=0;
                    for(int j=0;j<20;j++)confidence+=fit[j]*matches[j].weight;
                    confidence/=sum+.5f;
                }
            }
        }
        if(propose&&confidence<cutoff)return fallback;
        a.ax=rnd(result.x*10000);a.ay=rnd(result.y*10000);
        return a;
    }
};
