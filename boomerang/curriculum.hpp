// Training-only opponents with different shooting thresholds and movement habits.
// One in four matches remains pure self-play. PPO excludes all scripted rows.
#pragma once
#ifndef JD_TRAIN_PLAYER
#include "features.hpp"
#endif
namespace jd {
struct Style {
    int side=-1;
    float walk=0,orbit=0,forward=0,shot=0,dash=0,melee=0,attackDist=0;
    int lead=0;
    template<class RNG> void reset(RNG& rng){
        if(side<0)return;
        auto rnd=[&](){return (rng()>>8)/16777216.f;};
        walk=rnd()*2.5f;
        orbit=rnd()*6.f;
        forward=rnd()*4.f-.8f;
        shot=1.f+rnd()*8.f;
        dash=rnd()*6.f-4.8f;
        melee=rnd()*4.f;
        attackDist=2600+2500*rnd();
        lead=rng()%6;
    }
    void change(const Board& b,const Obs&o,const Features& f,float* v)const{
        if(!movable(o.me()))return;
        const auto& q=o.p[o.seat^1];
        bool armed=o.d[o.seat^1].st==D_HAND;
        float advance=f.dist>attackDist+600?forward:!armed?forward*.7f:-.5f;
        XY last=vel(o.me()).unit();
        for(int i=0;i<MOV;++i){
            XY u=dir(i);
            v[i]+=walk*last.dot(f.axis.rotate(u))+advance*u.x;
            if(armed&&f.dist<6100)v[i]+=orbit*std::abs(u.y);
        }
        v+=MOV;
        v[1]+=melee;
        for(int i=3;i<19;i++)v[i]+=dash;
        bool blocked=wall_between(b.at(o.t),o.me().x,o.me().y,rnd(f.target.x),rnd(f.target.y));
        float fire=(!q.vis||blocked)?-4.f:clip((attackDist+700-(f.target-f.me).len())*.0013f,0,1)*shot;
        for(int i=19;i<ACT;i++)v[i]+=fire;
    }
    void aimAt(const Board& b,const Obs&o,const Features& f,Action& a)const{
        if(a.act!=A_THROW||lead==0)return;
        const auto& q=o.p[o.seat^1];
        if(q.st==S_STUN||q.st==S_DASH||!q.vis)return;
        const float mult[]={0,0,1.6f,3.5f,6.f,8.7f};
        XY z=f.them;
        for(int i=0;i<mult[lead];++i){
            XY next=z+vel(q)*min(1.f,mult[lead]-i);
            if(b.pit(o.t,next)||circle_hits_wall(b.at(o.t),b.c->body_r,rnd(next.x),rnd(next.y)))break;
            z=next;
        }
        XY origin=f.me+XY{float(a.mx),float(a.my)}.unit()*245.f;
        a.ax=rnd(z.x-origin.x);a.ay=rnd(z.y-origin.y);
    }
};
}
