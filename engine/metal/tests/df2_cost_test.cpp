#include "strata/spec/df2_cost.hpp"
#include "strata/spec/window_rule.hpp"
#include <stdexcept>

void check(bool ok) { if (!ok) throw std::runtime_error("DFlash2 cost model"); }

int main() {
    using namespace strata::spec;
    Df2Cost cost;
    float p[7]{.8f,.8f,.8f,.8f,.8f,.8f,.8f};
    WindowRuleIn wr;
    wr.df2_active = wr.draft_on = true;
    wr.cap = wr.start = 8;
    wr.dprob = p; wr.draft_conf = .35;
    const int regular = choose_window(wr);
    check(regular == 5 && cost.select(3,100,regular,8,p)==5);
    for (int i=0; i<20; ++i) {
        cost.observe(3,100,5,50.,20.);
        cost.observe(3,100,3,22.,2.);
    }
    check(cost.select(3,100,5,8,p)==3);
    check(cost.select(1,100,5,8,p)==5);
    check(cost.select(3,131072,5,8,p)==5);
    check(cost.select(3,262144,5,8,p)==5);
    check(cost.select(3,100,5,8,nullptr)==5);
    p[0] = -1.;
    check(cost.select(3,100,5,8,p)==5);
    p[0] = .8f;
    for (int i=0; i<24; ++i) {
        cost.observe(1,100,5,50.,0.);
        cost.observe(1,100,6,45.,0.);
    }
    check(cost.select(1,100,5,8,p)==6);
    check(cost.select(1,100,5,5,p)==5);
    check(choose_window(wr)==regular);
    std::puts("DFlash2 cost policy PASS");
}
