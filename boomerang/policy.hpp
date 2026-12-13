// JDK8u341 : CPU policy for boomerang-1v1.
#include "features.hpp"
#ifdef JD_RISK
#include "risk.hpp"
#endif
#ifdef JD_TRACE
#include "tracking.hpp"
#endif
namespace jd {
struct Weights {
    std::vector<unsigned char> buf;
    size_t index=0;
    explicit Weights(const char* text){
#ifdef JD_COMPACT
        if((unsigned char)*text>=128){
            auto symbol=[&](){
                auto p=(const unsigned char*)text;text+=3;
                return (((p[0]&15u)<<12)|((p[1]&63u)<<6)|(p[2]&63u))-0x4e00u;
            };
            unsigned padding=symbol(),v=0,n=0;
            while(*text){
                v|=symbol()<<n;
                n+=14;
                if(!*text)n-=padding;
                while(n>=8){buf.push_back(v&255);v>>=8;n-=8;}
            }
            assert(n==0);
            return;
        }
#endif
        const char* full="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>:@^_";
        std::string ka=std::string(full)+char(96)+"{|}~";
        unsigned map[256]{};
        for(unsigned j=0;j<ka.size();j++)map[(unsigned char)ka[j]]=j;
        while(*text){
            unsigned v=0;
            for(int k=0;k<5;++k)v=v*85+map[(unsigned char)*text++];
            for(int k=3;k>=0;k--)buf.push_back((v>>(k*8))&255);
        }
    }
    unsigned cache=0;
    int bits=0;
    int next(){
#ifdef JD_SIX
        while(bits<6){cache|=unsigned(buf[index++])<<bits;bits+=8;}
        int value=int(cache&63u)-32;
        cache>>=6;bits-=6;
        return value;
#else
        return int((signed char)buf[index++]);
#endif
    }
    void read(void* x,size_t n){
        assert(index+n<=buf.size());std::memcpy(x,buf.data()+index,n);index+=n;
    }
};
template<int In,int Out>
struct Dense {
    alignas(64) float w[In][Out], b[Out];
    void init(Weights& src){
#ifdef JD_EQUALIZE
        bool first=src.index==0;
        float columns[In];
        if(first)src.read(columns,sizeof(columns));
#endif
        float scale[Out];src.read(scale,sizeof(scale));src.read(b,sizeof(b));
        for(int i=0;i<In;++i)for(int j=0;j<Out;++j)
            w[i][j]=scale[j]*src.next();
#ifdef JD_EQUALIZE
        if(first)for(int i=0;i<In;i++)for(int j=0;j<Out;++j)w[i][j]*=columns[i];
#endif
    }
    void forward(const float* input,float* output,bool act=true)const{
        std::memcpy(output,b,sizeof(b));
        for(int i=0;i<In;i++){
            const float v=input[i];
            if(v==0.f)continue;
            for(int k=0;k<Out;++k)output[k]+=v*w[i][k];
        }
        if(act)for(int j=0;j<Out;++j)output[j]/=1.f+std::exp(-output[j]);
    }
};
struct Policy {
    Dense<F,192> fc0;
    Dense<192,192> fc1;
    Dense<192,144> fc2;
    Dense<144,MASK> fc3;
    void load(const char* alternate=nullptr){
        Weights src(alternate?alternate:
/*$WEIGHTS$*/
        );
        fc0.init(src);fc1.init(src);fc2.init(src);fc3.init(src);
        assert(src.index==src.buf.size());
    }
    void predict(const float* x,float* out)const{
        alignas(64) float q[192],p[192];
        fc0.forward(x,q);fc1.forward(q,p);fc2.forward(p,q);fc3.forward(q,out,false);
    }
};

#include "tactics.hpp"
#ifdef JD_RISK
#include "shelter.hpp"
#endif
#ifdef JD_TRACE
#include "focus.hpp"
#include "adapt.hpp"
#endif
#include "control.hpp"
#include "parry.hpp"
struct Pilot {
    Control control;
    Parry parry;
#ifdef JD_TRACE
    Focus focus;
    MotionBook book;
#endif
#ifdef JD_RISK
    Shelter shelter;
#endif
    Board board;
    Navigator nav;
    Safety safety;
    Memory memory;
    Policy net;
    unsigned int seed=341;
    float moveTemp=.35f, actTemp=.25f;
    float shootBias=0, dashBias=0, meleeBias=0;
    float tune[16]={};
    bool guard=true, useNav=true;
    float random(){
        seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
        return ((seed>>9)+1.f)/8388609.f;
    }
    int select(const float* z,int n,float temp){
        int best=0;
        float bestVal=-1e9f;
        for(int i=0;i<n;i++){
            float val=z[i];
            if(val<-200.f)continue;
            if(temp>0)val-=temp*std::log(-std::log(random()));
            if(val>bestVal){best=i;bestVal=val;}
        }
        return best;
    }
    void init(const GameInfo& gi,const char* alternate=nullptr){
        board.init(gi.cfg,gi.M());
        nav.init(board);
        memory.reset({float(gi.spx[1-gi.seat]),float(gi.spy[1-gi.seat])});
        seed=(unsigned int)(gi.spx[gi.seat]*2971215073u+gi.spy[gi.seat]*1000081u+341u)|1u;
        net.load(alternate);
#ifdef JD_RISK
        shelter.load();
#endif
#ifdef JD_TRACE
        focus.load();
#endif
    }
    Action decide(const Obs& o){
        i64 start=thread_cpu_100ns();
        if(!o.me().alive)return {};
        Features f;
        alignas(64) float x[F],bias[MASK],pred[MASK];
        f.build(board,memory,o,x,bias);
        net.predict(x,pred);
        for(int i=0;i<MASK;i++)pred[i]+=bias[i];
        pred[MOV+1]+=meleeBias;
        for(int i=3;i<ACT;i++)pred[MOV+i]+=i<19?dashBias:shootBias;
        EarlyGame::priors(board,memory,o,f,pred,tune);
#ifdef JD_RISK
        float risk[RO]{};
        bool aware=shelter.adjust(board,memory,o,pred,risk,tune);
#endif
        int m=select(pred,MOV,moveTemp),a=select(pred+MOV,ACT,actTemp);
        Action act=f.decode(board,o,m,a);
#ifdef JD_TRACE
        act=focus.adjust(board,memory,o,f,m,act,tune);
        if(tune[14]>0){
            book.update(memory,o,f);
            act=book.refine(board,o,f,act,tune[14]);
        }
#endif
#ifdef JD_RISK
        if(aware&&act.act==A_THROW&&tune[11]>0&&risk[32+m]>tune[11])
            act=f.decode(board,o,m,0);
#endif
        if(useNav)act=nav.guide(board,o,f,act);
        act=control.run(board,o,f,act,tune);
        if(tune[12]>=5&&guard)act=parry.apply(board,o,f,safety,act,start);
        return guard?safety.finish(board,o,f,act,start):act;
    }
};
} // namespace jd
DART_MAIN(jd::Pilot)
