// Infer relative danger for 16 walking, dash and throw directions.
struct Shelter {
    Dense<RF,RW> l0;
    Dense<RW,RW> l1;
    Dense<RW,RO> head;
    void load(){
        Weights src(
/*$SHELTER$*/
        );
        l0.init(src);l1.init(src);head.init(src);assert(src.index==src.buf.size());
    }
    bool adjust(const Board& b,const Memory& h,const Obs& o,float* logits,float* risk,const float* tune)const{
        if(tune[8]==0||!RiskInput::applicable(o))return false;
        alignas(64) float x[RF],p[RW],q[RW];
        RiskInput::encode(b,h,o,x);
        l0.forward(x,p);l1.forward(p,q);head.forward(q,risk,false);
        for(int i=0;i<RO;++i)risk[i]=1.f/(1.f+std::exp(-risk[i]));
        float best=*std::min_element(risk,risk+MOV);
        for(int i=0;i<MOV;++i){
            logits[i]-=tune[8]*(risk[i]-best);
            logits[MOV+3+i]-=tune[9]*(risk[16+i]-best);
        }
        int m=int(std::max_element(logits,logits+MOV)-logits);
        float urgency=tune[10]*(risk[32+m]-risk[m]);
        for(int k=19;k<ACT;++k)logits[MOV+k]-=urgency;
        return true;
    }
};
