// Predict exposure to a throw that could already be under way but isn't visible yet.
#pragma once
#include "features.hpp"
namespace jd {
constexpr int RF=240, RW=112, RO=48;
struct RiskInput {
    static bool applicable(const Obs& o){
        if(o.t<5||!movable(o.me()))return false;
        const auto& q=o.p[1-o.seat];
        float ds=(pos(q)-pos(o.me())).len2();
        return q.vis&&o.d[1-o.seat].st==D_HAND&&q.st!=S_THROW&&q.timer<=6&&ds<7200.f*7200.f;
    }
    static void encode(const Board& b,const Memory& h,const Obs& o,float* x){
        const auto& p=o.me();const auto& q=o.p[1-o.seat];
        const auto& d=o.my_dart();
        XY me=pos(p),them=pos(q),u=(them-me).unit();
        XY center=forecast(b,q,them,4);
        Pack w{x,u};
        w.dist((me-them).len());w.dist((me-center).len());
        w.pair(center-me,.0004f);
        w.player(q,4);
        w.onehot(p.st,10);w.put(p.timer/5.f);w.pair(vel(p),.004f);w.put(p.cd*.05f);
        w.onehot(d.st,7);w.pair(pos(d)-them,.0004f);w.pair(vel(d),.001f);
        w.pair(b.center-me,.00032f);w.pair(b.center-them,.00032f);
        w.put(clip((o.t-240)*.01f));w.put(clip(b.life(o.t,me)*.025f));
        w.put(wall_between(b.at(o.t),q.x,q.y,p.x,p.y));
        // The rival is currently looking at our t-4 state. A projectile about to arrive
        // may have been aimed even earlier, based on our t-6 to t-8 positions.
        for(int dt:{1,2,3,4,5,6,7,8,10,12,14}){
            auto& a=h.rec[(o.t-min<int>(o.t,dt))&15];
            w.pair(a.us-me,.00095f);w.pair(a.speed,.004f);
            w.pair(a.them-them,.00085f);w.pair(a.otherSpeed,.004f);
            w.put(a.vis);
        }
        for(int dt:{4,5,6,7,8}){
            auto& a=h.rec[(o.t-min<int>(o.t,dt))&15];
            for(float lead:{0.f,2.5f,5.f,8.f}){
                XY line=(a.us+a.speed*lead-them).unit();
                w.put(clip(line.cross(me-them)*.0008f));
            }
        }
        for(int j=0;j<MOV;j++){
            XY v=u.rotate(dir(j));
            for(int r:{425,950,1975})w.put(b.terrain(o.t+r/250,me+v*r));
        }
        assert(w.n<=RF);
        std::fill(x+w.n,x+RF,0.f);
    }
};
}
