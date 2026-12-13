// Respond to a channelled recall, and avoid repeatedly channelling on a collapsing tile.
struct Control {
    int denied=0,last=-1;
    Dart previous{};
    void record(const Obs& o){
        if(!o.t){denied=0;last=-1;}
        auto& d=o.my_dart();
        if(o.t&&(previous.st==D_CALL||(previous.st==D_RISE&&previous.left==1))&&d.st==D_GROUND){
            last=o.t;++denied;
        }
        if(d.st==D_HAND)denied=0;
        previous=d;
    }
    static bool clear(const Board& b,int t,XY from,XY to){
        return !wall_between(b.at(t),rnd(from.x),rnd(from.y),rnd(to.x),rnd(to.y));
    }
    static Action head(XY u){return Safety::movement(u.unit());}
    Action recover(const Board& b,const Obs& o,const Features& f,Action a)const{
        auto& p=o.me();auto& d=o.my_dart();
        bool recall=a.act==A_RECALL||(p.st==S_RECALL&&!a.act&&!a.mx&&!a.my);
        if(!recall)return a;
        int life=b.life(o.t,f.me);
        int wait=p.st==S_RECALL?p.timer:b.c->recall_pre;
        if(life>wait+6&&(!denied||o.t-last>=12||f.dist<2400))return a;
        XY target=(life<wait+10||b.life(o.t,pos(d))<14)?b.center:pos(d);
        float best=-1e8f;
        for(int k=0;k<16;k++){
            XY v=dir(k),z=f.me+v*650;
            if(b.pit(o.t+3,z)||!Features::motionSafe(b,o.t,p,head(v)))continue;
            float merit=(target-f.me).unit().dot(v)-.7f*!clear(b,o.t,f.me,z)
                       +.04f*min(25,b.life(o.t,z))-.4f*max(0.f,v.dot(f.axis));
            if(merit>best){a=head(v);best=merit;}
        }
        return a;
    }
    // The first airborne tick is the last tick of the recall. A slash
    // resolves before movement of the returning projectile on that tick.
    Action intercept(const Board& b,const Obs& o,const Features& f,Action a,float mode)const{
        auto& e=o.d[1-o.seat];auto& p=o.me();
        if(!canAct(p)||o.my_dart().st!=D_HAND||!o.p[1-o.seat].vis)return a;
        if(mode>=3&&f.incoming.active&&e.st!=D_RISE&&f.dist>2400&&b.life(o.t,f.me)>10){
            XY to=f.incoming.next-f.me;
            if(f.incoming.canBlock&&to.len()<1470&&clear(b,o.t+1,f.me,f.incoming.next))
                return Safety::ability(A_MELEE,to.unit());
            if(mode>=4&&(e.st==D_BACK||e.st==D_CALL)&&f.dist>3400&&f.incoming.miss<2450&&
               f.incoming.eta>2&&f.incoming.eta<6&&a.act!=A_THROW){
                auto go=head(f.incoming.closest-f.me);
                if(Features::motionSafe(b,o.t,p,go))return go;
            }
        }
        if(e.st!=D_RISE)return a;
        int wait=e.left-f.lag-2;
        if(wait < -2||f.dist<1950||b.life(o.t,f.me)<=9)return a;
        XY z=pos(e);
        if(wait<0)for(int j=0;j<-wait;j++)z=z+(f.them-z).unit()*(150+80*j);
        if(wait<=0&&(z-f.me).len()<=1490&&clear(b,o.t+1,f.me,z))
            return Safety::ability(A_MELEE,(z-f.me).unit());
        if(mode>=2&&wait>0&&(z-f.me).len()<1350+230*wait&&f.dist>2950){
            XY step=(z-f.me).unit();
            auto go=head(step);
            if((z-f.me).len()<1080&&clear(b,o.t,f.me,z))return {};
            if(Features::motionSafe(b,o.t,p,go)&&b.life(o.t,f.me+step*250)>wait+9)return go;
        }
        return a;
    }
    // When the opponent is occupying the recall line, try to retrieve the
    // item in one dash. Simulate pickup on each tick, including pit crossings.
    Action pickup(const Board& b,const Obs& o,const Features& f,Action a,float mode)const{
        const auto& p=o.me();auto& d=o.my_dart();auto& c=*b.c;
        if(!canAct(p)||a.act==A_MELEE||d.st!=D_GROUND||f.incoming.active)return a;
        XY delta=pos(d)-f.me;
        float gap=delta.len();
        if(gap>3650)return a;
        bool armed=o.d[1-o.seat].st==D_HAND;
        if(mode<2&&armed&&f.dist<3100&&!denied)return a;
        XY u=delta.unit();
        if(gap<1100&&b.life(o.t,pos(d))>3){
            Action go=head(u);
            if(Features::motionSafe(b,o.t,p,go)&&clear(b,o.t,f.me,pos(d)))return go;
        }
        if(p.cd||b.pit(o.t+c.dash_pre-1,p.x,p.y)||a.act==A_DASH)return a;
        float best=mode>=3?-5.f:mode>=2?-.55f:.1f;
        for(int k=-12;k<=12;k++){
            float theta=.055f*k;
            auto z=Safety::ability(A_DASH,u.rotate({std::cos(theta),std::sin(theta)}));
            i64 ux,uy;scale_to(z.ax,z.ay,UNIT,ux,uy);
            i64 x=p.x,y=p.y;
            int pick=-1;
            for(int i=0;i<c.dash_t;i++){
                i64 vx=rdiv(ux*c.dash_v,UNIT),vy=rdiv(uy*c.dash_v,UNIT);
                move_body(b.at(o.t+c.dash_pre+i),c.body_r,x,y,vx,vy);
                if(pick<0&&(x-d.x)*(x-d.x)+(y-d.y)*(y-d.y)<=c.pick_r*c.pick_r)pick=i;
            }
            if(pick<0||b.pit(o.t+9,x,y))continue;
            XY end={float(x),float(y)};
            float dist=(end-f.target).len();
            float merit=1.1f-.13f*pick-.00016f*(end-b.center).len();
            if(armed)merit-=clip((4500-dist)*.0008f,0,1.9f);
            else merit+=dist<1400?.6f:dist<2600?-.24f:.1f;
            if(!clear(b,o.t+7,end,f.target))merit+=.75f;
            if(b.life(o.t,end)<20)merit-=1.2f;
            if(merit>best){best=merit;a=z;}
        }
        return a;
    }
    Action run(const Board& b,const Obs& o,const Features& f,Action a,const float* tune){
        record(o);
        if(tune[13]>=1000&&o.d[1-o.seat].st==D_HAND&&o.p[1-o.seat].st==S_FREE&&
           a.act==A_THROW&&f.dist>tune[13]){
            auto go=a;go.act=0;go.ax=go.ay=0;
            if(Features::motionSafe(b,o.t,o.me(),go))a=go;
        }
        if(tune[12])a=intercept(b,o,f,a,tune[12]>=5?tune[12]-4:tune[12]);
        if(tune[15])a=pickup(b,o,f,a,tune[15]);
        if(tune[13])a=recover(b,o,f,a);
        return a;
    }
};
