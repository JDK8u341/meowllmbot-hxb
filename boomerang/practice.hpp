// Optional local sparring in training. No official source is included in the submitted player.
#pragma once
#include "dart.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace practice {
namespace team {
#include "bench/official1.cpp"
}
namespace solo {
#include "bench/official2.cpp"
}

#ifdef JD_ROSTER
namespace carbon {
#include "bench/official3.cpp"
}
namespace fable {
#include "bench/official4.cpp"
}
#undef HOLD_B
#undef HOLD_MIN
#undef HOLD_RND
constexpr int count=4;
#else
constexpr int count=2;
#endif

// Each environment owns the complete state of its rival. Only read the delayed
// observations supplied by the game for that seat. Recreate the bot every game.
struct Rival {
    dart::GameInfo info;
    std::unique_ptr<team::Bot> first;
    std::unique_ptr<solo::Bot> second;
#ifdef JD_ROSTER
    std::unique_ptr<carbon::Bot> third;
    std::unique_ptr<fable::Bot> fourth;
#endif
    struct Context {
        const dart::GameInfo* previous;
        Context(const dart::GameInfo& gi):previous(dart::current_info()){
            dart::current_info()=&gi;
        }
        ~Context(){dart::current_info()=previous;}
    };
    void reset(const dart::Game& g,int side,int variant){
        info=g.info_for(side,10,1000);
        Context context(info);
        first.reset();second.reset();
#ifdef JD_ROSTER
        third.reset();fourth.reset();
        if(variant==2){third=std::make_unique<carbon::Bot>();third->init(info);return;}
        if(variant==3){fourth=std::make_unique<fable::Bot>();fourth->init(info);return;}
#endif
        if(variant==0){
            first=std::make_unique<team::Bot>();first->init(info);
        }else{
            second=std::make_unique<solo::Bot>();second->init(info);
        }
    }
    dart::Action act(const dart::Obs& o){
        Context context(info);
#ifdef JD_ROSTER
        if(third)return third->decide(o);
        if(fourth)return fourth->decide(o);
#endif
        return first?first->decide(o):second->decide(o);
    }
};
} // namespace practice
} // namespace
