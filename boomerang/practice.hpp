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

// Each environment owns the complete state of its rival. Only read the delayed
// observations supplied by the game for that seat. Recreate the bot every game.
struct Rival {
    dart::GameInfo info;
    std::unique_ptr<team::Bot> first;
    std::unique_ptr<solo::Bot> second;
    struct Context {
        const dart::GameInfo* previous;
        Context(const dart::GameInfo& gi):previous(dart::current_info()){
            dart::current_info()=&gi;
        }
        ~Context(){dart::current_info()=previous;}
    };
    void reset(const dart::Game& g,int side,bool use_team){
        info=g.info_for(side,10,1000);
        Context context(info);
        first.reset();second.reset();
        if(use_team){
            first=std::make_unique<team::Bot>();first->init(info);
        }else{
            second=std::make_unique<solo::Bot>();second->init(info);
        }
    }
    dart::Action act(const dart::Obs& o){
        Context context(info);
        return first?first->decide(o):second->decide(o);
    }
};
} // namespace practice
} // namespace
