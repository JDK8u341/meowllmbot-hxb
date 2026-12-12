// Fast single-process development benchmark. Validate final code with kit/play.py.
#define DART_NO_MAIN
#include <bits/stdc++.h>
#include "dart.hpp"
#include PLAYER_FILE
#ifdef JD_SIX
constexpr size_t alt_length=130320;
#else
constexpr size_t alt_length=171840;
#endif
#ifdef JD_MIRROR
#undef JD_SIX
#undef JD_TRACE
#undef JD_RISK
#endif
namespace opponent {
#include OPP_FILE
#ifdef JD_MIRROR
using Bot=jd::Pilot;
#endif
}
using namespace dart;
int main(int argc,char**argv){
    using namespace std;
    if(argc<2)return 1;
    int start=atoi(argv[1]);
    int n=argc>2?atoi(argv[2]):20;
    int pos=argc>3?atoi(argv[3]):0;
    int stride=argc>4?atoi(argv[4]):1;
    string names[]={"twinlakes","yinyang","stonecircle","skybridge","ruins","icefloes"};
    array<shared_ptr<Map>,6> maps;
    for(int i=0;i<6;i++){
        maps[i]=make_shared<Map>();
        ifstream file("kit/maps/"+names[i]+".txt");
        stringstream ss;ss<<file.rdbuf();
        if(!parse_map(ss.str(),*maps[i]).empty())return 2;
    }
    int id;float mt,at,shoot,dash,melee;int guard,nav;
    Config c;
    string line;
    while(getline(cin,line)){
        istringstream spec(line);
        if(!(spec>>id>>mt>>at>>shoot>>dash>>melee>>guard>>nav))return 4;
        string file="-",alt;
        if(spec>>file && file!="-"){
            ifstream data(file);
            if(!(data>>alt)||alt.size()!=alt_length)return 5;
        }
        vector<float> tuning;
        for(float v;spec>>v;)tuning.push_back(v);
        if(tuning.size()>16)return 6;
        for(int i=pos;i<n*12;i+=stride){
            int us=i%2,idx=(i/2)%6;
            SplitMix64 rng(23771ULL*(i/2)+start);
            Game g(c,maps[idx],false,rng.next()>>33);
            auto pilot=make_unique<jd::Pilot>();
            auto gi=g.info_for(us,10,1000);auto gj=g.info_for(1-us,10,1000);
            current_info()=&gi;
            pilot->init(gi,alt.empty()?nullptr:alt.c_str());
            copy(tuning.begin(),tuning.end(),pilot->tune);
            pilot->moveTemp=mt;pilot->actTemp=at;
            pilot->shootBias=shoot;pilot->dashBias=dash;pilot->meleeBias=melee;
            pilot->guard=guard;pilot->useNav=nav;
            current_info()=&gj;
            auto opp=make_unique<opponent::Bot>();
            call_init(*opp,gj,0);
            while(!g.over){
                Action a[2];
                current_info()=&gi;a[us]=pilot->decide(g.observe(us));
                current_info()=&gj;a[1-us]=opp->decide(g.observe(1-us));
                if(!action_in_range(a[us],c))return 3;
                g.step(a);
            }
            auto& p=g.p[us];auto& q=g.p[1-us];
            cout<<id<<" "<<i<<" "<<(g.winner==us?1.:g.winner<0?.5:0.)<<" "<<g.t<<" "<<p.cause<<" "<<q.cause
                <<" "<<p.n_throw<<" "<<p.n_dash<<" "<<p.n_block<<" "<<p.n_pick<<'\n';
        }
        cout.flush();
    }
}
