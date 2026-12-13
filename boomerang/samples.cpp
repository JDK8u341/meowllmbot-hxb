// Replay our local practice data on the official simulator. Input features always
// come from observe(). Use later positions only for the supervised targets.
#define DART_NO_MAIN
#include "tracking.hpp"
#include "risk.hpp"
#include <random>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <map>
using namespace jd;
using namespace std;
struct Arena{shared_ptr<Map> m;Board b;};
Config cfg;
map<string,Arena> arena;
mt19937 eng(341);
using Frame=array<Obs,2>;
#ifdef DEFENSE
#include "risk_labels.hpp"
#else
struct Sample{
    float x[TRACE],y[TARGETS];
};
int examples(const vector<Frame>& states,const Board& b,int us,int skip,ostream& file){
    Memory h;
    const int n=states.size()-1;
    h.reset(pos(states[0][1-us].me()));
    int count=0;
    for(int t=0;t+4<=n;++t){
        const Obs& o=states[t][us];h.update(o);
        const auto& q=o.p[1-us];
        if(!q.vis||!o.me().alive||!q.alive||t<5)continue;
        float r=(forecast(b,q,pos(q),8)-pos(o.me())).len();
        if(r<550||r>7000||int(eng()%skip))continue;
        if(o.my_dart().st!=D_HAND&&eng()%4)continue;
        if(!canAct(o.me())&&eng()%3)continue;
        XY move=eng()%2?vel(o.me()).unit():dir(eng()%16);
        XY start=Tracking::release(b,o,move);
        Tracking tracker;
        Sample s{};
        tracker.encode(b,h,o,start,s.x);
        XY target[9]{};
        for(int i=0;i<=8;i++){
            const auto& p=states[min(n,t+i)][1-us].me();
            target[i]=pos(p);
            if(i<=4 && i>0 && p.st==S_THROW)s.y[RAYS]=1;
        }
        for(int k=0;k<RAYS;k++){
            XY u=tracker.direction(k),z=start;
            for(int j=2;j<8;++j){
                XY next=z+u*(cfg.dart_v-(j-2)*cfg.dart_dec);
                XY v0=z-target[j],v1=next-target[j+1],delta=v1-v0;
                float a=clip(-v0.dot(delta)/max(1.f,delta.len2()),0,1);
                float miss=(v0+delta*a).len();
                float success=clip((810-miss)/175.f,0,1);
#ifdef JD_BLIND
                // They first observe the throw on step 5. At step 6 a free
                // opponent with their dart can already complete a counter.
                const Obs& later=states[min(n,t+5)][1-us];
                if(j>=5&&later.my_dart().st==D_HAND&&canAct(later.me()))
                    success*=j==5?.75f:j==6?.22f:.08f;
                else
#endif
                if(j>=5)success*=j==5?.90f:j==6?.61f:.30f;
                s.y[k]=max(s.y[k],success);
                z=next;
            }
        }
        file.write((const char*)&s,sizeof(s));count++;
    }
    return count;
}
#endif
int main(int argc,char**argv){
    if(argc<2)return 1;
    ofstream file(argv[1],ios::binary);
    ofstream validation;
    if(argc>4)validation.open(argv[4],ios::binary);
    int skip=argc>2?atoi(argv[2]):1;
    if(skip<1||skip>1000000||!file||(argc>4&&!validation))return 5;
    int games=0,count=0;
    string mapid;
    unsigned long long seed;
    int seat,n;
    while(cin>>mapid>>seed>>seat>>n){
        if(seat<0||seat>1||n<1||n>cfg.steps)return 6;
        auto& a=arena[mapid];
        if(!a.m){
            a.m=make_shared<Map>();
            ifstream f("kit/maps/"+mapid+".txt");stringstream ss;ss<<f.rdbuf();
            if(!f||!parse_map(ss.str(),*a.m).empty())return 2;
            a.b.init(cfg,*a.m);
        }
        vector<Frame> states;
        Game g(cfg,a.m,false,seed);
        for(int j=0;j<n;++j){
            states.push_back({g.observe(0),g.observe(1)});
            Action m[2];
            for(auto& v:m)if(!(cin>>v.mx>>v.my>>v.act>>v.ax>>v.ay))return 3;
            if(!g.over)g.step(m);
        }
        states.push_back({g.observe(0),g.observe(1)});
        if(n!=g.t)return 4;
        // Keep games with the same spawn seed on the same side of the split.
        auto& stream=argc>4 && seed%13==0?validation:file;
        count+=examples(states,a.b,seat,skip,stream);
        if(argc>3)count+=examples(states,a.b,1-seat,skip*2,stream);
        games++;
    }
    if(!file||(argc>4&&!validation))return 5;
    cerr<<games<<" replays, "<<count<<" labeled samples"<<endl;
}
