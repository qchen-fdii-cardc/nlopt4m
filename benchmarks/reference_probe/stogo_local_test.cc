#include <cassert>
#include <cfloat>
#include <cmath>
#include "global.h"
#include "local.h"

class Quadratic : public Global {
public:
    double target[2];
    double weight[2];
    int calls;
    double points[128][2];
    Quadratic(TBox &box, GlobalParams p) : Global(box, nullptr, nullptr, p), calls(0) {}
    double ObjectiveGradient(RCRVector x, RVector &gradient, whichO which) override {
        assert(which == OBJECTIVE_AND_GRADIENT && calls < 128);
        double result = 0;
        for (int i = 0; i < 2; ++i) {
            points[calls][i] = x(i);
            double d = x(i) - target[i];
            result += weight[i] * d * d;
            gradient(i) = 2 * weight[i] * d;
        }
        ++calls;
        return result;
    }
};

int main()
{
    const int counts[] = {4, 7, 3, 2, 0, 3};
    const int statuses[] = {LS_New, LS_New, LS_Out, LS_MaxEvalTime, LS_Old, LS_Old};
    const double traces[3][7][2] = {
        {{0,0}, {0.85749292571254432,-0.51449575542752657},
         {0.57166195047502955,-0.34299717028501775}, {0.5,-0.29999999999999993}},
        {{0,0}, {0.20395425411200108,-0.97898041973760508},
         {0.067984751370667021,-0.32632680657920171},
         {0.384270933125685,-0.22109296058874667},
         {0.5707462084030972,-0.32657895841264073},
         {0.49972214866788667,-0.30006139725261038},
         {0.50000364305585099,-0.29999878031479393}},
        {{0,0}, {0.042874646285627219,-0.02572478777137633},
         {0.12862393885688167,-0.077174363314128983}}
    };
    for (int which = 0; which < 6; ++which) {
        TBox domain(2), box(2);
        for (int i = 0; i < 2; ++i) { domain.lb(i) = -2; domain.ub(i) = 2; }
        box = domain;
        if (which == 2) box.ub(0) = 0.1;
        if (which >= 4) {
            Trial old(2);
            old.xvals(0) = which == 4 ? 0.05 : 0.5;
            old.xvals(1) = which == 4 ? 0 : -0.3;
            old.objval = 7;
            box.AddTrial(old);
        }
        int nevals = 0;
        nlopt_stopping stop = {};
        stop.n = 2; stop.nevals_p = &nevals; stop.maxeval = which == 3 ? 2 : 100;
        GlobalParams params = {};
        params.stop = &stop;
        Quadratic global(domain, params);
        global.target[0] = 0.5; global.target[1] = -0.3;
        global.weight[0] = 1; global.weight[1] = which == 1 ? 8 : 1;
        Trial t(2);
        t.xvals(0) = 0; t.xvals(1) = 0;
        double maxgrad = 0;
        RVector unused(2);
        MacEpsilon = eps();
        int status = local(t, box, domain, 0.1, &maxgrad, global, -1, unused, &stop);
        assert(status == statuses[which] && nevals == counts[which]);
        for (int i = 0; i < nevals; ++i)
            for (int j = 0; j < 2; ++j)
                assert(std::fabs(global.points[i][j] - traces[which >= 3 ? 0 : which][i][j]) < 1e-12);
        if (which == 2 || which == 3)
            assert(t.objval == DBL_MAX);
        else if (which >= 4) {
            assert(t.objval == 7);
            assert(t.xvals(0) == (which == 4 ? 0 : 0.5));
        } else
            assert(maxgrad == (which == 1 ? 4.8 : 1.0));
    }
}
