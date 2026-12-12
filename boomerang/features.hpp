// JDK8u341 | Relative observations, legal actions and fixed-step arena geometry.
// This header is shared verbatim between training and the deployed policy.
#pragma once
#include "dart.hpp"
#include <array>
#include <cmath>
#include <algorithm>
#include <cassert>
namespace jd {
using namespace dart;
using std::min;
using std::max;
constexpr int F=320, V=64, MOV=16, ACT=32, MASK=MOV+ACT;
struct XY {
    float x=0,y=0;
    XY operator+(XY z)const{return {x+z.x,y+z.y};}
    XY operator-(XY z)const{return {x-z.x,y-z.y};}
    XY operator*(float c)const{return {x*c,y*c};}
    float dot(XY z)const{return x*z.x+y*z.y;}
    float cross(XY z)const{return x*z.y-y*z.x;}
    float len2()const{return x*x+y*y;}
    float len()const{return std::sqrt(len2());}
    XY unit()const{float l=len(); return l>0.01f? *this*(1/l):XY{1,0};}
    XY rotate(XY z)const{return {x*z.x-y*z.y,x*z.y+y*z.x};}
    XY left()const{return {-y,x};}
};
template<class T> inline XY pos(const T& a){return {float(a.x),float(a.y)};}
template<class T> inline XY vel(const T& a){return {float(a.vx),float(a.vy)};}
inline XY aim(const Player& a){return {a.ax*.001f,a.ay*.001f};}
inline float clip(float x,float lo=-1.f,float hi=1.f){return min(hi,max(lo,x));}
inline XY dir(int j){
    static const XY u[16]={{1,0},{.92387953f,.38268343f},{.70710678f,.70710678f},{.38268343f,.92387953f},
        {0,1},{-.38268343f,.92387953f},{-.70710678f,.70710678f},{-.92387953f,.38268343f},
        {-1,0},{-.92387953f,-.38268343f},{-.70710678f,-.70710678f},{-.38268343f,-.92387953f},
        {0,-1},{.38268343f,-.92387953f},{.70710678f,-.70710678f},{.92387953f,-.38268343f}};
    return u[j&15];
}
inline i64 rnd(float v){return v<0?i64(v-.5f):i64(v+.5f);}
inline bool movable(const Player&p){return p.st==S_FREE||p.st==S_THROW||p.st==S_THROWN||p.st==S_RECALL;}
inline bool canAct(const Player&p){return p.st==S_FREE||p.st==S_RECALL;}
inline bool inDash(const Config& c,const Player&p){return p.st==S_DASH&&p.timer>c.dash_post&&p.timer<=c.dash_t+c.dash_post;}

struct Board {
    const Config* c=nullptr;
    const Map* m=nullptr;
    std::vector<Map> phases;
    XY center;
    void init(const Config& cfg, const Map& base){
        c=&cfg; m=&base;
        center={base.width()*.5f,base.height()*.5f};
        phases.clear(); phases.push_back(base);
        for(int w=0;w<base.nwave;w++) phases.push_back(live_map(cfg,base,wave_fall_step(cfg,w)));
    }
    const Map& at(int t)const{
        auto& cfg=*c;
        return phases[t<cfg.col_start?0:min(int(phases.size())-1,1+int((t-cfg.col_start)/cfg.col_every))];
    }
    bool pit(int t,i64 x,i64 y)const{return cell_of_point(*c,*m,x,y,t)==C_PIT;}
    bool pit(int t,XY p)const{return pit(t,rnd(p.x),rnd(p.y));}
    float terrain(int t,XY p)const{
        if(p.x<0||p.y<0) return -1;
        int x=int(p.x*(1.f/CELL)),y=int(p.y*(1.f/CELL));
        int tag=m->at(x,y);
        if(tag==C_PIT)return -1;
        int w=m->wave(x,y);
        if(w>=0){
            int left=int(c->col_start+w*c->col_every)-t;
            if(left<=0)return -1;
            if(left<24)return -.95f+.02f*left;
        }
        return tag==C_WALL?1.f:tag==C_GRASS?.25f:0.f;
    }
    // Earliest deadline for the tile; only a hint, exact boundary cases use pit().
    int life(int t,XY p)const{
        int x=cell_index(rnd(p.x)),y=cell_index(rnd(p.y));
        auto f=wave_fall_step(*c,m->wave(x,y));
        return f<0?1000:int(f)-t;
    }
};
struct Memory {
    XY last{};
    int unseen=0;
    struct Snap {XY us,them,speed,otherSpeed; bool vis;};
    Snap rec[16]{};
    void reset(XY opponent){last=opponent;unseen=0;}
    void update(const Obs&o){
        const auto& p=o.p[o.seat^1];
        if(p.vis){last=pos(p);unseen=0;}else ++unseen;
        rec[o.t&15]={pos(o.me()),last,vel(o.me()),vel(p),!!p.vis};
    }
};
struct Flow {
    XY now, dirn, next, later, closest;
    float eta=20, miss=1e4f, side=0;
    bool active=false,canBlock=false;
};
// Carry delayed observations forward in the visible world; no access to enemy inputs.
inline XY forecast(const Board& b,const Player& p, XY z,int lag) {
    const Config& c=*b.c;
    if(!p.vis)return z;
    if(p.st==S_DASH){
        int left=std::clamp<int>(p.timer-c.dash_post,0,c.dash_t);
        int wait=max(0,int(p.timer-c.dash_post-c.dash_t));
        int n=std::clamp(lag-wait,0,left);
        return z+aim(p)*(c.dash_v*n);
    }
    if(p.st==S_STUN){
        float v=0,s=1;
        for(int i=0;i<lag&&i<p.timer;i++){v+=s;s*=.001f*c.kick_keep;}
        return z+vel(p)*v;
    }
    if(!movable(p)||p.st==S_RECALL)return z;
    return z+vel(p)*min(2.35f,.61f*lag);
}
inline Flow trajectory(const Board& b,int t,const Player& p,const Dart& d,XY owner,XY target,int delay){
    const Config& c=*b.c;
    Flow h{};
    XY z=pos(d),u=vel(d)*.001f;
    int age=d.age,st=d.st,remain=d.left,pre=0;
    if(st==D_HAND&&p.st==S_THROW){
        z=owner+vel(p); u=aim(p); pre=p.timer; remain=c.range;st=D_OUT;age=0;
    }
    if(st==D_RISE){st=D_CALL;pre=d.left;age=0;}
    if(!dart_flying(st))return h;
    h.active=true;
    for(int j=-delay;j<8;j++){
        XY z0=z;
        float step=0;
        if(pre>0)pre--;
        else if(st==D_OUT){
            step=min<i64>(remain,max(c.dart_vmin,c.dart_v-age*c.dart_dec));
            remain-=int(step); age++;
            z=z+u*step;
            if(remain<=0) {st=D_BACK;age=0;}
        }else{
            int n=age-(st==D_BACK?c.dart_hang:0);age++;
            step=n<0?0:min(c.ret_v0+n*c.ret_acc,st==D_BACK?c.ret_v:c.recall_v);
            XY aimpoint=forecast(b,p,owner,max(0,j+delay+1));
            u=(aimpoint-z).unit(); z=z+u*min(step,(aimpoint-z).len());
        }
        bool stop=false;
        if(step>0 && !(st==D_CALL&&c.recall_wall)){
            i64 hx,hy;
            if(seg_wall(b.at(t+j),rnd(z0.x),rnd(z0.y),rnd(z.x),rnd(z.y),hx,hy)){
                z={float(hx),float(hy)}; stop=true;
            }
        }
        if(st!=D_OUT && !pre && (forecast(b,p,owner,max(0,j+delay+1))-z).len2()<=c.catch_r*c.catch_r)stop=true;
        if(j>=0){
            if(j==0) {h.now=z0;h.dirn=z-z0;h.next=z;h.later=z;h.canBlock=!stop&&(z-target).len2()<=c.slash_reach*c.slash_reach;}
            if(j==2) h.later=z;
            XY a=z0-target,v=z-z0;float f=clip(-a.dot(v)/max(.001f,v.len2()),0,1);
            XY q=a+v*f;float ds=q.len();
            if(ds<h.miss){
                h.eta=j+f;h.miss=ds;h.closest=target+q;h.side=v.unit().cross(q);
            }
        }
        if(stop){if(j<0)h.active=false;break;}
    }
    return h;
}


struct Pack {
    float *dst; XY axis;
    int n=0;
    void put(float x){dst[n++]=x;}
    void pair(XY q,float scale){put(clip(q.dot(axis)*scale,-2,2));put(clip(axis.cross(q)*scale,-2,2));}
    void dist(float d){
        put(clip(d/8000,0,2));put(clip((d-3400)/2400));
        for(int r:{1200,2300,3600,5000,7000})put(clip(1.f-std::abs(d-r)*.00067f,0,1));
    }
    void onehot(int id,int k){for(int i=0;i<k;i++)put(i==id);}
    void player(const Player&p, int delay){
        onehot(p.st,10);
        put(p.timer*.125f);put(clip((p.timer-delay)*.25f));put(p.cd*.05f);
        put(p.cd<=delay);put(p.expose*.05f);put(p.vis);
        pair(vel(p),1.f/250);pair(aim(p),1);put(vel(p).len()*.002f);
    }
    void projectile(const Dart& d,const Flow& h,XY self,XY foe) {
        onehot(d.st,7);put(clip(d.left/7200.f));put(d.age*.07f);
        XY z=d.st==D_HAND?self:pos(d);
        pair(z-self,.00036f);pair(z-foe,.00036f);pair(vel(d),.001f);
        put(clip((z-self).len()*.00025f));put(clip((z-foe).len()*.00025f));
        put(h.active);
        if(h.active){
            pair(h.now-foe,.0006f);pair(h.dirn,.001f);pair(h.next-foe,.0006f);
            pair(h.later-foe,.0006f);pair(h.closest-foe,.001f);
            put(clip(h.side*.001f));put(clip(h.eta*.2f));put(clip(h.miss*.0007f));
            put(h.miss<720);put(h.canBlock);
        }else for(int i=0;i<15;++i)put(0);
    }
};
struct Features {
    XY me,them,axis,target;
    Flow incoming,outgoing;
    float dist;
    int lag;
    void build(const Board& b,Memory& memory,const Obs& o,float* x,float* bias){
        const auto& c=*b.c;
        const auto& p=o.me(); const auto& q=o.p[o.seat^1];
        const auto& d=o.my_dart(); const auto& e=o.d[o.seat^1];
        const int t=int(o.t);
        lag=min(t,int(c.delay));
        memory.update(o);
        me=pos(p);them=memory.last;
        dist=(them-me).len();axis=(them-me).unit();
        target=forecast(b,q,them,lag+2);
        incoming=trajectory(b,t,q,e,them,me,lag);
        outgoing=trajectory(b,t,p,d,me,target,0);
        Pack w{x,axis};
        w.dist(dist);w.dist((target-me).len());w.pair(target-me,.00035f);
        w.pair(b.center-me,.00024f);w.pair(b.center-them,.00024f);
        w.pair((b.center-me).unit(),1);
        w.put(clip((t-c.col_start)/100.f));w.put(clip((c.steps-t)*.01f));
        w.put(clip(b.life(t,me)/45.f));w.put(clip(b.life(t,them)/45.f));
        w.put(clip(memory.unseen*.1f));w.put(clip(t*.025f));
        w.put(clip(b.terrain(t,me)*4.f));w.put(clip(b.terrain(t,them)*4.f));
        w.put(wall_between(b.at(t),p.x,p.y,rnd(them.x),rnd(them.y)));
        w.player(p,0);w.player(q,lag);
        w.projectile(d,outgoing,me,target);
        w.projectile(e,incoming,them,me);
        for(int i:{1,3,5,8,12}){
            const auto& a=memory.rec[(t-min(t,i))&15];
            w.pair(me-a.us,.001f);w.pair(them-a.them,.001f);
            w.pair(a.speed,.004f);w.pair(a.otherSpeed,.004f);
            w.put(clip(((a.us-a.them).len()-dist)*.0007f));
        }
        for(int i=0;i<16;i++){
            XY u=axis.rotate(dir(i));
            for(int r:{350,900,1650,3000})w.put(b.terrain(t+r/250,me+u*r));
        }
        for(int i=0;i<8;i++){
            XY u=axis.rotate(dir(i*2));
            for(int r:{600,1400,2700})w.put(b.terrain(t+lag,them+u*r));
        }
        // Terrain behind both avatars matters for the post-stun positions.
        for(int s:{-1,1}){
            XY z=s>0?them:me;
            for(int i=-2;i<=2;i++)w.put(b.terrain(t+c.kick_stun,z+axis.rotate(dir(i))*(s*2800)));
        }
        w.put(d.st==D_HAND&&incoming.canBlock);w.put(p.cd==0&&canAct(p));
        w.put(p.st==S_FREE&&d.st==D_HAND);w.put(e.st==D_HAND&&q.timer<=lag);
        w.put(clip((incoming.miss-720.f)*.002f));w.put(clip((outgoing.miss-720.f)*.002f));
        assert(w.n<=F);
        std::fill(x+w.n,x+F,0.f);
        // Add log-priors to the move and action logits. Walk independent of attack angle.
        float* a=bias+MOV;
        std::fill(bias,bias+MASK,-1e4f);
        bool free=canAct(p);
        if(movable(p))for(int i=0;i<MOV;i++){
            XY u=axis.rotate(dir(i));
            float h=b.terrain(t,me+u*310);
            bias[i]=h<0?-1.85f:h>.9f?-.4f:0;
        }
        bias[0]=max(bias[0],0.f);
        a[0]=p.st==S_RECALL?-1.5f:0.f;
        int lock=int(c.slash_pre+c.slash_post);
        if((free||inDash(c,p)) && (dist<4100||incoming.canBlock|| (target-me).len()<2900)){
            a[1]=(target-me).len()<1450?.45f:incoming.canBlock&&incoming.miss<800?.7f:-3.25f;
            if(b.life(t,me)<=lock&&!inDash(c,p))a[1]=-1e4f;
        }
        if(free&&(d.st==D_GROUND||d.st==D_RISE))a[2]=p.st==S_RECALL?1.35f:-1.8f;
        if(free&&p.cd==0&&b.life(t,me)>c.dash_pre){
            for(int i=0;i<MOV;i++){
                XY u=axis.rotate(dir(i));
                float h=b.terrain(t+c.dash_pre+c.dash_t+c.dash_post,me+u*(c.dash_t*c.dash_v));
                a[3+i]=h<-.4f?-8.f:-5.9f;
            }
        }
        if(free&&d.st==D_HAND&&dist<c.range+1700){
            for(int s=-6;s<=6;s++){
                a[25+s]=(dist>5700?-6.9f:dist>4500?-5.65f:-4.35f)-.25f*std::abs(s);
            }
        }
    }
    void critic(const Game& g,int seat,float* x)const{
        const auto& q=g.p[1-seat];const auto& e=g.d[1-seat];
        Pack w{x,axis};
        w.dist((pos(q)-me).len());w.pair(pos(q)-them,.001f);w.pair(pos(q)-me,.0003f);
        w.player(q,0);
        w.onehot(e.st,7);
        w.pair(pos(e)-me,.0005f);w.pair(vel(e),.001f);w.pair(pos(e)-pos(q),.0005f);
        w.put(e.left*.0002f);w.put(e.age*.1f);
        XY v=vel(e).unit(),r=pos(e)-me;
        w.put(clip(r.dot(v)*.0005f));w.put(clip(r.cross(v)*.001f));w.put(clip((r.len()-720)*.001f));
        w.pair(pos(g.d[seat])-pos(q),.0005f);
        w.put(clip((pos(g.d[seat])-pos(q)).len()*.00045f));
        assert(w.n<=V); std::fill(x+w.n,x+V,0.f);
    }


    static bool motionSafe(const Board& b,int t,const Player& p,Action a){
        auto& c=*b.c;
        if(!movable(p))return true;
        int pct=(p.st==S_THROW||p.st==S_THROWN||a.act==A_THROW)?int(c.throw_move):100;
        i64 nx=0,ny=0;
        if(a.mx||a.my)scale_to(a.mx,a.my,rdiv(c.run_v*pct,100),nx,ny);
        nx-=p.vx;ny-=p.vy;cap_len(nx,ny,c.acc);
        i64 vx=p.vx+nx,vy=p.vy+ny,xx=p.x,yy=p.y;
        move_body(b.at(t),c.body_r,xx,yy,vx,vy);
        return !b.pit(t,xx,yy);
    }
    static bool dashSafe(const Board& b,int t,const Player&p,Action a){
        auto& c=*b.c;
        if(b.pit(t+c.dash_pre-1,p.x,p.y))return false;
        i64 ux,uy,x=p.x,y=p.y;
        scale_to(a.ax,a.ay,UNIT,ux,uy);
        for(int j=0;j<c.dash_t;j++){
            i64 vx=rdiv(ux*c.dash_v,UNIT),vy=rdiv(uy*c.dash_v,UNIT);
            move_body(b.at(t+c.dash_pre+j),c.body_r,x,y,vx,vy);
        }
        return !b.pit(t+c.dash_pre+c.dash_t+c.dash_post-1,x,y);
    }
    static bool cancelSafe(const Board& b,int t,const Player&p){
        auto& c=*b.c;
        i64 vx=p.vx,vy=p.vy,x=p.x,y=p.y;
        for(int i=0;i<3;i++){
            i64 ax=-vx,ay=-vy;cap_len(ax,ay,c.acc);
            vx+=ax;vy+=ay;
            move_body(b.at(t+i),c.body_r,x,y,vx,vy);
            if(b.pit(t+i,x,y))return false;
        }
        return !b.pit(t+c.slash_pre+c.slash_post-1,x,y);
    }
    Action decode(const Board& b,const Obs& o, int move,int choice)const{
        auto& p=o.me();auto& q=o.p[1-o.seat];auto& c=*b.c;
        Action a;
        auto walk=[&](int i){XY v=axis.rotate(dir(i));a.mx=rnd(v.x*10000);a.my=rnd(v.y*10000);};
        auto face=[&](XY v){v=v.unit();a.ax=rnd(v.x*10000);a.ay=rnd(v.y*10000);};
        int t=o.t;
        if(choice==1){
            if(!inDash(c,p)||cancelSafe(b,t,p)){
                XY predicted=forecast(b,q,them,lag+c.slash_pre);
                XY at=me;
                if(inDash(c,p)) at=at+vel(p);
                XY u=predicted-at;
                if(incoming.canBlock&&o.my_dart().st==D_HAND&&incoming.miss<850)u=incoming.next-at;
                a.act=A_MELEE;face(u);return a;
            }
        }else if(choice==2){
            if(p.st==S_FREE)a.act=A_RECALL;
            return a;
        }else if(choice>=3&&choice<19){
            a.act=A_DASH;
            for(int h:{0,1,-1,2,-2}){
                face(axis.rotate(dir(choice-3+h)));
                if(dashSafe(b,t,p,a))return a;
            }
            a=Action{};
        }
        if(!movable(p))return a;
        walk(move);
        if(choice>=19){
            a.act=A_THROW;
            int eta=std::clamp<int>(int(dist/750.f)+1,2,11);
            XY aimAt=forecast(b,q,them,lag+eta+c.throw_pre);
            XY start=me+axis.rotate(dir(move))*(float(c.run_v)*.01f*c.throw_move*c.throw_pre);
            XY guess=aimAt-start;
            // Spread is measured in projected lateral distance, with finer control near the center.
            int h=choice-25;
            float offset=h*(255.f+37.f*std::abs(h));
            if(q.st==S_DASH||q.st==S_STUN||q.timer>lag+2)offset*=.62f;
            face(guess+guess.unit().left()*offset);
        }
        if(!motionSafe(b,t,p,a)){
            for(int j=1;j<=8;j++)for(int s:{1,-1}){
                walk(move+s*j);if(motionSafe(b,t,p,a))return a;
            }
            a.mx=a.my=0;
        }
        return a;
    }
};
} // namespace jd
