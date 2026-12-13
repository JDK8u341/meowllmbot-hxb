// Produce synthetic training games from our policies only. No external submissions.
#define DART_NO_MAIN
#include <random>
#include <fstream>
#ifndef PLAYER_FILE
#define PLAYER_FILE "player.cpp"
#endif
#include PLAYER_FILE
#include "encoded_size.hpp"
using namespace dart;
using namespace std;
int main(int argc,char** argv){
    if(argc<6)return 1;
    int shard=atoi(argv[1]),workers=atoi(argv[2]),games=atoi(argv[3]);
    unsigned start=strtoul(argv[4],nullptr,10);
    vector<string> weights;
    for(int i=5;i<argc;i++){
        ifstream file(argv[i]);
        string s;if(!(file>>s)||s.size()!=alt_length)return 2;
        weights.push_back(move(s));
    }
    string names[]={"twinlakes","yinyang","stonecircle","skybridge","ruins","icefloes"};
    array<shared_ptr<Map>,6> maps;
    for(int i=0;i<6;i++){
        maps[i]=make_shared<Map>();
        ifstream file("kit/maps/"+names[i]+".txt");
        stringstream ss;ss<<file.rdbuf();
        if(!parse_map(ss.str(),*maps[i]).empty())return 3;
    }
    Config c;
    for(int index=shard;index<games;index+=workers){
        mt19937 random(start+index*3779);
        auto unit=[&](){return (random()>>8)*(1.f/16777216);};
        unsigned seed=random()>>1;
        int mid=index%6;
        Game g(c,maps[mid],false,seed);
        GameInfo gi[2];
        auto pilot=make_unique<jd::Pilot[]>(2);
        for(int k=0;k<2;++k){
            gi[k]=g.info_for(k,10,1000);current_info()=&gi[k];
            auto& p=pilot[k];
            p.init(gi[k],weights[random()%weights.size()].c_str());
            p.seed=random()|1;
            p.moveTemp=.1f+1.1f*unit();
            p.actTemp=.12f+.82f*unit();
            p.shootBias=unit()*6-1;
            p.dashBias=unit()*5-3.5f;
            p.meleeBias=unit()*3-1;
            p.tune[3]=9.f*unit();
            p.tune[4]=unit()<.26f?0:1;
            p.tune[5]=.22f+.62f*unit();
            p.tune[6]=.08f+.18f*unit();
            p.guard=unit()<.85f;
            p.useNav=unit()<.75f;
#ifdef JD_COMPETITIVE
            p.moveTemp=.2f+.58f*unit();
            p.actTemp=.15f+.57f*unit();
            p.shootBias=3.f*unit()-.75f;
            p.dashBias=unit()*1.8f-1.1f;
            p.meleeBias=unit()*1.5f-.75f;
            p.tune[3]=unit()<.2f?4.f*unit():0;
            p.tune[4]=unit()<.08f?0:1;
            p.tune[5]=unit()<.1f?.4f:1;
            p.tune[6]=0;
            p.tune[12]=unit()<.25f?2:6;
            p.tune[13]=unit()<.15f?1:2800+1400*unit();
            p.tune[14]=unit()<.3f?0:320+unit()*170;
            p.tune[15]=unit()<.1f?0:2;
            p.guard=p.useNav=true;
#endif
        }
        ostringstream content;
        while(!g.over){
            Action act[2];
            for(int i=0;i<2;i++){
                current_info()=&gi[i];
                auto& a=act[i];a=pilot[i].decide(g.observe(i));
                if(!action_in_range(a,c))return 4;
                content<<a.mx<<' '<<a.my<<' '<<a.act<<' '<<a.ax<<' '<<a.ay<<' ';
            }
            content<<'\n';
            g.step(act);
        }
        cout<<names[mid]<<' '<<seed<<' '<<(random()%2)<<' '<<g.t<<'\n'<<content.str();
    }
    return 0;
}
