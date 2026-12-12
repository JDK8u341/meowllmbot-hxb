// Counterfactual starts for a single latent attack. For up to four ticks our new
// intent is unknown to the rival. Its actual release is a useful supervision signal.
struct Attack {
    XY z[8];
    int first=0,last=0;
    bool find(const vector<Frame>& v,int t,int rival,const Board& b){
        const int n=int(v.size());
        int r=max(0,t-2);
        for(;r<min(n,t+5);r++){
            auto& d=v[r][rival].my_dart();
            if(d.st==D_OUT&&d.age==0)break;
        }
        if(r>=min(n,t+5))return false;
        auto& d=v[r][rival].my_dart();
        auto& c=*b.c;
        XY q=pos(d),u=vel(d)*.001f;
        first=max(0,r-t);last=first;
        for(int j=r;j<t+7;++j){
            XY next=q+u*max(c.dart_vmin,c.dart_v-c.dart_dec*(j-r));
            i64 hx,hy;
            bool wall=seg_wall(b.at(j),rnd(q.x),rnd(q.y),rnd(next.x),rnd(next.y),hx,hy);
            if(wall)next={float(hx),float(hy)};
            if(j>=t){
                z[j-t]=q;z[j-t+1]=next;
                last=j-t+1;
            }
            if(wall)break;
            q=next;
        }
        return last>first;
    }
    float scenario(const Board& b,const Obs& o,XY unit,int mode)const{
        auto& c=*b.c;auto& p=o.me();
        i64 x=p.x,y=p.y,vx=p.vx,vy=p.vy;
        float danger=0;
        for(int i=0;i<last;i++){
            XY now={float(x),float(y)};
            if(mode==1&&i>=c.dash_pre&&i<c.dash_pre+c.dash_t){
                vx=rnd(unit.x*c.dash_v);vy=rnd(unit.y*c.dash_v);
            }else{
                int v=mode==1?0:mode==2&&i<4?125:250;
                i64 ax=rnd(v*unit.x)-vx,ay=rnd(v*unit.y)-vy;
                cap_len(ax,ay,c.acc);vx+=ax;vy+=ay;
            }
            move_body(b.at(o.t+i),c.body_r,x,y,vx,vy);
            if(i<first)continue;
            XY u=z[i]-now,delta=z[i+1]-XY{float(x),float(y)}-u;
            float d=(u+delta*clip(-u.dot(delta)/max(1.f,delta.len2()),0,1)).len();
            float hit=clip((800-d)/155,0,1);
            if(i>2)hit*=1-(i-2)*.172f;
            danger=max(danger,hit);
        }
        return danger;
    }
};
struct RiskRow{float x[RF],y[RO];};
int examples(const vector<Frame>& v,const Board& b,int us,int skip,ostream& file){
    Memory h;
    h.reset(pos(v[0][1-us].me()));
    int n=0;
    for(int t=0;t+1<int(v.size());t++){
        const Obs& o=v[t][us];h.update(o);
        if(!RiskInput::applicable(o))continue;
        if(skip>1&&eng()%skip!=0)continue;
        Attack a;
        bool active=a.find(v,t,1-us,b);
        if(!active&&eng()%8)continue;
        RiskRow row{};
        RiskInput::encode(b,h,o,row.x);
        XY u=(pos(o.p[1-us])-pos(o.me())).unit();
        if(active)for(int i=0;i<RO;i++)row.y[i]=a.scenario(b,o,u.rotate(dir(i)),i/MOV);
        file.write((const char*)&row,sizeof(row));
        n++;
    }
    return n;
}
