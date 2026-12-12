// Features for predicting the target's path, using the same four-tick-old view.
#pragma once
#include "features.hpp"
namespace jd {
constexpr int TRACE=192, RAYS=47, TARGETS=48;
struct Tracking {
    XY origin,axis;
    float range;
    XY direction(int i)const{
        float a=(i-23)*.0625f;
        return axis.rotate({std::cos(a),std::sin(a)});
    }
    // Predict the release point from a movement command, including acceleration and walls.
    static XY release(const Board& b,const Obs& o,XY move){
        const auto& c=*b.c;const auto& p=o.me();
        i64 x=p.x,y=p.y,vx=p.vx,vy=p.vy;
        XY v=move*(c.run_v*c.throw_move*.01f);
        for(int j=0;j<c.throw_pre;++j){
            i64 ax=rnd(v.x)-vx,ay=rnd(v.y)-vy;
            cap_len(ax,ay,c.acc);vx+=ax;vy+=ay;
            move_body(b.at(o.t+j),c.body_r,x,y,vx,vy);
        }
        return {float(x),float(y)};
    }
    void encode(const Board& b,const Memory& mem,const Obs& o,XY start,float* x){
        const auto& q=o.p[1-o.seat];const auto& e=o.d[1-o.seat];
        XY z=pos(q),me=pos(o.me());
        XY expected=forecast(b,q,z,8);
        origin=start;
        range=(expected-start).len();
        axis=(expected-start).unit();
        Pack w{x,axis};
        w.dist(range);w.dist((z-start).len());
        w.pair(z-start,.00036f);w.pair(expected-z,.0008f);
        w.player(q,4);w.onehot(e.st,7);
        w.pair(pos(e)-z,.00042f);w.pair(vel(e),.001f);
        w.put(e.left*.0002f);w.put(e.age*.08f);
        w.pair(b.center-z,.00032f);w.pair((b.center-z).unit(),1);
        w.pair(b.center-start,.00025f);
        w.put(clip(b.life(o.t,z)*.025f));w.put(clip((o.t-240)*.01f));
        w.put(wall_between(b.at(o.t),q.x,q.y,rnd(start.x),rnd(start.y)));
        w.pair(vel(o.me()),.004f);w.pair(start-me,.004f);
        for(int dt:{1,2,3,4,6,8,12}){
            auto& h=mem.rec[(o.t-min<int>(o.t,dt))&15];
            w.pair(z-h.them,.001f);w.pair(h.otherSpeed,.004f);
            w.pair(h.us-start,.00065f);w.pair(h.speed,.004f);
            w.put(h.vis);
        }
        for(int j=0;j<16;j++){
            XY u=axis.rotate(dir(j));
            for(int r:{500,1100,1850,2650})w.put(b.terrain(o.t+r/250,z+u*r));
        }
        assert(w.n<=TRACE);
        std::fill(x+w.n,x+TRACE,0.f);
    }
};
}
