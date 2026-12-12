// Deployment-only helpers. Keep their physics identical to the official engine.
struct Navigator {
    int nx=0,ny=0;
    static constexpr int spacing=CELL/2;
    std::vector<float> d;
    XY node(int i) const {return {float((i%nx)*spacing),float((i/nx)*spacing)};}
    void init(const Board& b){
        nx=int(b.m->width()/spacing)+1;ny=int(b.m->height()/spacing)+1;
        d.assign(nx*ny,1e7f);
        std::vector<bool> walk(nx*ny);
        std::vector<std::pair<float,int>> queue;
        for(int i=0;i<nx*ny;i++){
            XY p=node(i);
            walk[i]=!b.pit(0,p)&&!circle_hits_wall(*b.m,b.c->body_r,i64(p.x),i64(p.y));
            if(walk[i]&&(p-b.center).len()<550){
                d[i]=(p-b.center).len();queue.emplace_back(-d[i],i);
            }
        }
        std::make_heap(queue.begin(),queue.end());
        while(!queue.empty()){
            std::pop_heap(queue.begin(),queue.end());
            auto el=queue.back();queue.pop_back();
            int i=el.second;
            if(-el.first>d[i])continue;
            for(int sx=-1;sx<=1;sx++)for(int sy=-1;sy<=1;sy++){
                if(!(sx||sy))continue;
                int j=i+nx*sy+sx;
                if(j<0||j>=nx*ny||!walk[j]||std::abs(j%nx-i%nx)>1)continue;
                if(sx&&sy&&(!walk[i+nx*sy]||!walk[i+sx]))continue;
                float c=d[i]+spacing*(sx&&sy?1.414214f:1.f);
                if(c>=d[j])continue;
                d[j]=c;queue.emplace_back(-c,j);std::push_heap(queue.begin(),queue.end());
            }
        }
    }
    float distance(XY x)const{
        float ans=1e7f;
        int gx=int(x.x/spacing+.5f),gy=int(x.y/spacing+.5f);
        for(int i=max(0,gy-1);i<=min(ny-1,gy+1);i++)
            for(int j=max(0,gx-1);j<=min(nx-1,gx+1);j++){
                int k=i*nx+j;
                if(d[k]<ans)ans=min(ans,d[k]+(node(k)-x).len());
            }
        return ans;
    }
    Action guide(const Board& b,const Obs& o,const Features& f,Action policy)const{
        const auto& p=o.me();auto& c=*b.c;
        int t=o.t;
        if(p.st!=S_FREE||o.my_dart().st!=D_HAND||o.d[1-o.seat].st!=D_HAND||f.incoming.active)return policy;
        float r=(f.me-b.center).len(),start=distance(f.me);
        bool late=b.life(t,f.me)<16 && r>2200;
        if(!late&&(f.dist<7200||r<2150||t>125||!o.p[1-o.seat].vis))return policy;
        if(start>=1e6f)return policy;
        Action best=policy;
        float value=-1e8f;
        // Compare short exact routes on the static distance field. Connect islands by dash.
        XY offset={.98078528f,.19509032f};
        for(int j=0;j<33;j++){
            XY u=j==32?(b.center-f.me).unit():dir(j/2);
            if(j&1)u=u.rotate(offset);
            i64 mx=rnd(u.x*10000),my=rnd(u.y*10000);
            for(int dash=0;dash<2;dash++){
                if(dash&&(p.cd||(!late&&(f.dist<9050||t>15||r<3750))))continue;
                if(dash&&b.pit(t+c.dash_pre-1,f.me))continue;
                int n=dash?int(c.dash_t):5;
                i64 x=p.x,y=p.y,vx=p.vx,vy=p.vy,ux,uy;
                if(dash)scale_to(mx,my,UNIT,ux,uy);
                else scale_to(mx,my,c.run_v,ux,uy);
                bool ok=true;
                for(int h=0;h<n;h++){
                    if(dash){vx=rdiv(ux*c.dash_v,UNIT);vy=rdiv(uy*c.dash_v,UNIT);}
                    else{
                        i64 ax=ux-vx,ay=uy-vy;
                        cap_len(ax,ay,c.acc);vx+=ax;vy+=ay;
                    }
                    int ft=t+h+(dash?c.dash_pre:0);
                    move_body(b.at(ft),c.body_r,x,y,vx,vy);
                    if((!dash||h==n-1)&&b.pit(ft+(dash?c.dash_post:0),x,y)){ok=false;break;}
                }
                if(!ok)continue;
                XY end={float(x),float(y)};
                float dist=distance(end);
                float gain=start-dist-(dash?1020.f:0.f);
                if(dash&&b.life(t,end)<15)gain-=4000;
                if(late)gain+=40*clip(float(b.life(t,end)),0,40);
                if(!late&&dash&&(end-f.them).len()<6200)gain-=1200;
                gain+=u.dot((b.center-f.me).unit())*33;
                if(gain>value){
                    value=gain;
                    best=dash?Action{0,0,A_DASH,mx,my}:Action{mx,my};
                }
            }
        }
        return best;
    }
};

struct Safety {
    struct Record { Player p; Dart d; Action a; };
    Record recent[MAX_DELAY+2];
    static int idx(int t){return t%(MAX_DELAY+2);}
    static Action movement(XY d){return Action{rnd(d.x*10000),rnd(d.y*10000)};}
    static Action ability(int k,XY d){return Action{0,0,k,rnd(d.x*10000),rnd(d.y*10000)};}
    struct World { Game game; Action other; float weight=0; };
    // Project the delayed world to the current tick with our actual action history.
    int worlds(const Board& b,const Obs& o,const Features& f,World* pool)const{
        const int us=o.seat, them=1-us;
        const auto& p=o.p[them];
        int from=o.t-f.lag;
        Game base(info(),o);
        base.p[us]=recent[idx(from)].p;base.p[us].team=info().team[us];
        base.d[us]=recent[idx(from)].d;base.t=from;
        XY prior=vel(p).len()>25?vel(p).unit():f.axis*(-1.f);
        XY side=f.axis.left();
        int n=0;
        int count= o.d[them].st==D_OUT?2:5;
        XY guess[]={prior,{},side,side*(-1.f),f.axis*(-1.f)};
        for(int i=0;i<count;++i){
            auto& w=pool[n];
            auto& g=w.game;g=base;
            w.other=movement(guess[i]);
            w.weight=i==0?1.3f:i==1?1.f:.85f;
            for(int j=from;j<o.t&&!g.over;j++){
                Action a[2]{};
                a[us]=recent[idx(j)].a;a[them]=w.other;
                if(g.p[them].st==S_RECALL)a[them]={};
                g.step(a);
            }
            if(g.over)continue;
            if(g.d[us].st!=o.my_dart().st)w.weight*=.2f;
            g.p[us]=o.me();g.p[us].team=info().team[us];
            g.d[us]=o.my_dart();
            ++n;
        }
        return n;
    }
    static float cost(const World* pool,int n,int us,Action a,int steps){
        float total=0;
        for(int i=0;i<n;i++){
            Game g=pool[i].game;
            Action ac[2]{};
            ac[us]=a;ac[1-us]=pool[i].other;
            float val=0;
            for(int j=0;j<steps&&!g.over;j++){
                if(j>0){ac[us].act=A_NONE;ac[us].ax=ac[us].ay=0;}
                if(g.p[1-us].st==S_RECALL)ac[1-us]={};
                g.step(ac);
                if(!g.p[us].alive){
                    val=g.p[us].cause==K_FALL?(j<2||a.act==A_DASH||a.act==A_MELEE?1.f:.025f):1.f-.105f*j;
                    if(!g.p[1-us].alive)val*=.42f;
                    break;
                }
                if(!g.p[1-us].alive){val=-.04f;break;}
                if(g.d[1-us].st==D_GROUND||g.d[1-us].st==D_HAND)break;
            }
            total+=pool[i].weight*val;
        }
        return total;
    }
    Action protect(const Board& b,const Obs& o,const Features& f,Action base,i64 start)const{
        const auto& p=o.me();
        if(!movable(p)&&!inDash(*b.c,p))return base;
        const auto& q=o.p[1-o.seat];const auto& e=o.d[1-o.seat];
        if(!q.vis||!(q.st==S_THROW||dart_flying(e.st)||(e.st==D_RISE&&e.left<=5)))return base;
        if(f.incoming.active&&f.incoming.miss>3200 && e.st==D_OUT)return base;
        World pool[5];
        int n=worlds(b,o,f,pool);if(!n)return base;
        int us=o.seat;
        bool returning=e.st==D_BACK||e.st==D_CALL||e.st==D_RISE;
        int steps=returning?5:4;
        float initial=cost(pool,n,us,base,steps);
        if(initial<.11f*n)return base;
        Action best=base;
        float bestCost=initial;
        auto consider=[&](Action z,float penalty){
            float value=penalty*n+cost(pool,n,us,z,steps);
            if(value<bestCost){best=z;bestCost=value;}
        };
        if((canAct(p)||inDash(*b.c,p))&&o.my_dart().st==D_HAND&&Features::cancelSafe(b,o.t,p)){
            const int per=min(n,2);
            for(int i=0;i<per;i++){
                Game g=pool[i].game;
                Action a[2]{};a[1-us]=pool[i].other;
                a[us]=ability(A_MELEE,f.axis);
                g.step(a);
                XY intercept=pos(g.d[1-us])-pos(g.p[us]);
                if(inDash(*b.c,p))intercept=intercept-vel(g.p[us])*.5f;
                consider(ability(A_MELEE,intercept.unit()),.085f);
            }
        }
        if(movable(p)){
            XY desired=XY{float(base.mx),float(base.my)}.unit();
            for(int i=0;i<16;i++){
                if((i&3)==0&&thread_cpu_100ns()-start>46000)break;
                XY u=f.axis.rotate(dir(i));
                auto a=movement(u);
                float extra=(1-u.dot(desired))*.018f;
                consider(a,.045f+extra);
                if(base.act==A_THROW){
                    a.act=base.act;a.ax=base.ax;a.ay=base.ay;
                    consider(a,.025f+extra);
                }
            }
            consider({},.11f);
            if(bestCost>.20f*n&&p.cd==0&&canAct(p)){
                for(int i=0;i<16;i+=2){
                    if(thread_cpu_100ns()-start>49000)break;
                    auto a=ability(A_DASH,f.axis.rotate(dir(i)));
                    if(Features::dashSafe(b,o.t,p,a))consider(a,.15f);
                }
            }
        }
        return best;
    }
    Action finish(const Board& b,const Obs& o,const Features& f,Action a,i64 start){
        Action final=protect(b,o,f,a,start);
        recent[idx(o.t)]={o.me(),o.my_dart(),final};
        return final;
    }
};

// At midrange a projectile can reach us before the throw appears in our observation.
// Try to leave the lanes a rival could aim at using *their* delayed view of us.
struct EarlyGame {
    static void priors(const Board& b,const Memory& mem,const Obs& o,const Features& f,
                       float* logits,const float* tune){
        const auto& p=o.me();const auto& q=o.p[o.seat^1];
        if(!movable(p)||!q.vis||f.dist>7400)return;
        bool hand=o.d[o.seat^1].st==D_HAND;
        float reach=(f.target-f.me).len();
        bool line=!wall_between(b.at(o.t),p.x,p.y,rnd(f.target.x),rnd(f.target.y));
        if((tune[0]||tune[3])&&hand&&q.st!=S_THROW&&o.t>=4){
            XY lanes[9];
            for(int i=0;i<3;++i){
                const auto& old=mem.rec[(o.t-min<int>(o.t,4+2*i))&15];
                for(int j=0;j<3;j++){
                    XY guess=old.us+old.speed*(j*3.f);
                    lanes[i*3+j]=(guess-f.target).unit().left();
                }
            }
            const auto& c=*b.c;
            float amp=tune[0]*(line?1.f:.36f)*clip((7000-reach)*.00067f,.15f,1.f);
            for(int i=0;i<MOV;i++){
                XY u=f.axis.rotate(dir(i));
                i64 x=p.x,y=p.y,vx=p.vx,vy=p.vy;
                float value=0;
                for(int t=0;t<4;t++){
                    i64 dx=rnd(u.x*c.run_v)-vx,dy=rnd(u.y*c.run_v)-vy;
                    cap_len(dx,dy,c.acc);vx+=dx;vy+=dy;
                    move_body(b.at(o.t+t),c.body_r,x,y,vx,vy);
                    if(b.pit(o.t+t,x,y)){
                        value-=t==0?2.f:.7f/(1+t);
                        break;
                    }
                    if(t==1||t==3){
                        XY end={float(x)-f.target.x,float(y)-f.target.y};
                        float prob=0;
                        for(auto n:lanes){
                            float d=std::abs(n.dot(end));
                            prob+=clip((1380.f-d)/1120.f,0,1);
                        }
                        value-=prob*(1.f/13.f);
                        value+=vel(p).unit().dot(u)*.037f;
                    }
                }
                logits[i]+=value*amp+tune[3]*std::abs(dir(i).y);
            }
        }
        if(canAct(p)&&o.my_dart().st==D_HAND){
            float fire=tune[1]*clip((5050-reach)*.0009f,0,1)*(line?1.f:.15f);
            for(int i=19;i<ACT;i++)logits[MOV+i]+=fire-tune[2]*std::abs(i-25);
        }
    }
};
