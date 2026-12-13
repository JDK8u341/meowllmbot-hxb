// Vectorized self-play on the official simulator. One game per environment.
// Even rows are seat 0, odd rows seat 1. Decisions use Game::observe only.
#define DART_NO_MAIN
#if defined(JD_ROSTER) && !defined(JD_ASTRA)
#define JD_ASTRA
#endif
#if defined(JD_TRAIN_SAFETY) && !defined(JD_TRAIN_PLAYER)
#error JD_TRAIN_SAFETY requires a packaged player with the tactics code
#endif
#ifdef JD_TRAIN_PLAYER
#include JD_TRAIN_PLAYER
#else
#include "features.hpp"
#endif
#include "curriculum.hpp"
#include <omp.h>
#ifdef JD_ASTRA
#include "practice.hpp"
#endif
#include <fstream>
#include <random>
#include <atomic>
#include <chrono>
using namespace jd;
namespace {
struct MapInfo {
#ifdef JD_ELITE
    Navigator nav;
#endif
    std::shared_ptr<Map> map;
    Board board;
    std::vector<XY> starts;
};
Config cfg;
#ifdef JD_TRAIN_PLAYER
// Optional fixed direction predictor. The policy still selects when to throw.
Focus fixed_focus;
#endif
MapInfo maps[6];
const char* names[6]={"twinlakes","yinyang","icefloes","skybridge","ruins","stonecircle"};
struct Env {
    std::mt19937 rng;
    Memory mem[2];
    Features f[2];
    Obs o[2];
    Game g;
    int mid;
    Style style;
#ifdef JD_ELITE
    bool regular=false;
#endif
#ifdef JD_TRAIN_SAFETY
    Safety safety[2];
#ifdef JD_CONTROL
    Control control[2];
#ifdef JD_COUNTER
    Parry parry[2];
#ifdef JD_BOOK
    MotionBook book[2];
    int hold=0;
#endif
#endif
#endif
    GameInfo info[2];
#endif
#ifdef JD_ASTRA
    std::unique_ptr<practice::Rival> rival;
#endif
    float last, mix=.35f;
    const Board& board()const{return maps[mid].board;}
    float rand01(){return (rng()>>8)*(1.f/16777216);}
    float potential(int i)const{
        const auto& p=g.p[i];const auto& d=g.d[i];
        auto& b=board();
        float dist=(pos(p)-b.center).len();
        float value= -.024f*min(9.f,dist*.001f);
        if(d.st==D_HAND)value+=.092f;
        else if(d.st==D_GROUND||d.st==D_RISE)value-=.018f*min(4.f,(pos(p)-pos(d)).len()*.001f);
        else value+=.024f;
        value-=.036f*clip(p.cd*.08f,0,1);
        if(p.st==S_STUN)value-=.14f;
        if(g.in_grass(i)&&!p.expose)value+=.02f;
        value-=.12f*clip(1.f-b.life(g.t,pos(p))/32.f,0,1);
        return value;
    }
    void reset(){
        style.reset(rng);
#ifdef JD_BOOK
        hold=rng()%5;
#endif
#ifdef JD_ELITE
        // Most league opponents should mimic their deployment settings.
        regular=rand01()<.72f;
#endif
        mid=rng()%6;
        auto& entry=maps[mid];
        g=Game(cfg,entry.map,false,rng());
        if(rand01()<mix){
            auto& a=entry.starts;
            for(int i=0;i<25;i++){
                XY p=a[rng()%a.size()],q=a[rng()%a.size()];float r=(p-q).len();
                if(r<1850||r>7900||wall_between(*entry.map,p.x,p.y,q.x,q.y))continue;
                for(int k=0;k<2;++k){
                    XY z=k==0?p:q;
                    g.p[k].x=g.spx[k]=g.d[k].x=rnd(z.x);
                    g.p[k].y=g.spy[k]=g.d[k].y=rnd(z.y);
                    if(rand01()<.2f)g.p[k].cd=rng()%15;
                }
                g.snapshot();break;
            }
        }
        for(int i=0;i<2;i++)mem[i].reset(pos(g.p[1-i]));
#ifdef JD_ASTRA
        if(rival)rival->reset(g,style.side,rng()%practice::count);
#endif
#ifdef JD_TRAIN_SAFETY
        for(int i=0;i<2;++i)info[i]=g.info_for(i,10,1000);
#endif
        last=potential(0)-potential(1);
    }
    void encode(float* in){
        for(int k=0;k<2;k++){
            o[k]=g.observe(k);
            float* x=in+k*(F+V+MASK);
            f[k].build(board(),mem[k],o[k],x,x+F+V);
            f[k].critic(g,k,x+F);
#ifdef JD_ELITE
            if(!regular&&k==style.side)
#else
            if(k==style.side)
#endif
                style.change(board(),o[k],f[k],x+F+V);
        }
    }
    void step(const int* a, float* out, float* st, float shaping){
        Action act[2];int kinds[2]{};
        for(int i=0;i<2;i++){
            act[i]=f[i].decode(board(),o[i],a[2*i],a[2*i+1]);
#ifdef JD_TRAIN_PLAYER
            bool altered=style.side==i;
#ifdef JD_ELITE
            altered=altered&&!regular;
#endif
            if(altered && style.lead<3){
                style.aimAt(board(),o[i],f[i],act[i]);
            }else if(act[i].act==A_THROW || altered){
                const float tune[]={0,0,0,0,1,altered?.52f:1.f,altered?.14f:0.f,0};
                act[i]=fixed_focus.adjust(board(),mem[i],o[i],f[i],a[2*i],act[i],tune);
            }
#else
            if(style.side==i)style.aimAt(board(),o[i],f[i],act[i]);
#endif
#ifdef JD_ASTRA
            if(i==style.side&&rival){
                act[i]=rival->act(o[i]);
                kinds[i]=act[i].act;st[10+kinds[i]]++;
                continue;
            }
#endif
#ifdef JD_TRAIN_SAFETY
#ifdef JD_ELITE
            act[i]=maps[mid].nav.guide(board(),o[i],f[i],act[i]);
#endif
#ifdef JD_CONTROL
            float responses[16]={0,0,0,0,0,0,0,0,0,0,0,0,3,1};
#ifdef JD_COUNTER
            responses[12]=2;responses[15]=2;
#ifdef JD_BOOK
            if(i==style.side&&hold){
                book[i].update(mem[i],o[i],f[i]);
                act[i]=book[i].refine(board(),o[i],f[i],act[i],190.f+hold*85.f);
                responses[13]=2500+hold*350;
            }
#endif
#endif
            act[i]=control[i].run(board(),o[i],f[i],act[i],responses);
#endif
            // Only the final action passed to the engine enters the local history.
            auto* previous=current_info();
            current_info()=&info[i];
#ifdef JD_COUNTER
            act[i]=parry[i].apply(board(),o[i],f[i],safety[i],act[i],thread_cpu_100ns());
#endif
            act[i]=safety[i].finish(board(),o[i],f[i],act[i],thread_cpu_100ns());
            current_info()=previous;
#endif
            kinds[i]=act[i].act;
            st[10+kinds[i]]++;
        }
        g.step(act);
        float end=g.over;
        float now=g.over?0.f:(potential(0)-potential(1));
        float r=shaping*(.997f*now-last);
        last=now;
        float cost=0;
        if(g.over){
            st[0]++;st[1]+=g.t;st[2]+=g.winner==0;st[3]+=g.winner==1;
            for(int k=0;k<2;++k){
                auto& p=g.p[k];
                st[4]+=p.k_dart;st[5]+=p.k_slash;st[6]+=p.k_fall;
                st[7]+=p.cause==K_FALL&&p.killer<0;
                st[8]+=p.n_block;st[9]+=p.n_clash;
                st[15]+=p.kick_hits;
                st[16]+=p.n_dash_melee;
                st[17]+=p.n_throw;
                st[18]+=p.n_pick;
            }
            r+=g.winner==0?1.f:g.winner==1?-1.f:0.f;
            if(style.side>=0){
                st[19]+=g.winner<0?.5f:float(g.winner!=style.side);
                st[20]++;
#ifdef JD_ASTRA
                if(rival){st[21]+=g.winner<0?.5f:float(g.winner!=style.side);st[22]++;}
#endif
            }
            if(g.winner==-1)cost=g.t>=g.cf.steps?.2f:.03f;
            reset();
        }
        out[0]=r-cost; out[1]=end;
        out[2]=-r-cost;out[3]=end;
    }
};
std::vector<Env> envs;
constexpr int stat_size=23;
int threads=1;
}
extern "C" int stat_count(){return stat_size;}
extern "C" int init_env(int count,int nt,int seed, float mix, float* start, int variety){
#ifdef JD_TRAIN_PLAYER
    fixed_focus.load();
#endif
    threads=nt;
    omp_set_dynamic(0);
    for(int m=0;m<6;m++){
        MapInfo& a=maps[m];
        a.map=std::make_shared<Map>();
        std::ifstream in(std::string("kit/maps/")+names[m]+".txt");
        std::ostringstream txt;txt<<in.rdbuf();
        if(!in||!parse_map(txt.str(),*a.map).empty())return -1;
        a.board.init(cfg,*a.map);
#ifdef JD_ELITE
        a.nav.init(a.board);
#endif
        a.starts.clear();
        for(int y=500;y<a.map->height();y+=250)for(int x=500;x<a.map->width();x+=250){
            XY p={float(x),float(y)};
            if((p-a.board.center).len2()<5600.f*5600&&!a.board.pit(0,x,y)&&!circle_hits_wall(*a.map,cfg.body_r,x,y))
                a.starts.push_back(p);
        }
        if(a.starts.empty())return -2;
    }
    envs.clear();envs.resize(count);
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int i=0;i<count;i++){
        envs[i].rng.seed(seed+i*619);
        constexpr int side[4]={1,0,1,-1};
        envs[i].style.side=variety?side[i%4]:-1;
#ifdef JD_ASTRA
        // Alternate the seat taken by a fixed opponent.
#ifdef JD_ROSTER
#if defined(JD_ELITE) && !defined(JD_BALANCED)
        bool official=i%16==0 || i%16==9;
#else
        bool official=i%8==0 || i%8==5;
#endif
#else
        bool official=i%16==0 || i%16==9;
#endif
        if(variety && official)envs[i].rival=std::make_unique<practice::Rival>();
#endif
        envs[i].mix=mix;envs[i].reset();
        envs[i].encode(start+2*i*(F+V+MASK));
    }
    return F+V+MASK;
}
extern "C" void rollout(const int* a,float* next,float* out,float* stats,float shaping,float mix){
    int count=envs.size();
    #pragma omp parallel num_threads(threads)
    {
        float st[stat_size]{};
#ifdef JD_ASTRA
        #pragma omp for schedule(dynamic,2)
#else
        #pragma omp for schedule(static)
#endif
        for(int i=0;i<count;i++){
            auto& e=envs[i];e.mix=mix;
            e.step(a+4*i,out+4*i,st,shaping);
            e.encode(next+2*i*(F+V+MASK));
        }
        #pragma omp critical
        for(int j=0;j<stat_size;j++)stats[j]+=st[j];
    }
}
#ifdef BENCH
int main(int argc,char** argv){
    int n=argc>1?atoi(argv[1]):512;
    std::vector<float>x(2*n*(F+V+MASK)),r(4*n);
    std::vector<int>a(4*n);
    float stats[stat_size]{};
    if(init_env(n,argc>2?atoi(argv[2]):6,129,.5f,x.data(),1)<0)return 1;
    auto t=std::chrono::steady_clock::now();
    std::mt19937 gen(3);
    for(int i=0;i<300;i++){
        for(int k=0;k<2*n;k++){
            const float* bias=&x[(k+1)*(F+V+MASK)-MASK];
            a[2*k]=gen()%MOV;
            int m=gen()%ACT;
            a[2*k+1]=bias[MOV+m]>-100?m:0;
        }
        rollout(a.data(),x.data(),r.data(),stats,1,.5f);
    }
    double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    std::cout<<n*600/secs<<" agent steps/s; "<<stats[0]<<" matches\n";
    for(auto v:stats)std::cout<<v<<' ';
    std::cout<<std::endl;
}
#endif
