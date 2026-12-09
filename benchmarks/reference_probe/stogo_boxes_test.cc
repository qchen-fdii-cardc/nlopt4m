#include <cassert>
#include <cmath>
#include "nlopt.h"
#include "global.h"

class Probe : public Global {
public:
    Probe(TBox &box, GlobalParams p) : Global(box, nullptr, nullptr, p) {}
    using Global::FillRegular;
    using Global::FillRandom;
};

int main()
{
    TBox box(2), samples(2);
    box.lb(0) = -2; box.ub(0) = 4;
    box.lb(1) = 0; box.ub(1) = 2;
    GlobalParams p = {};
    p.det_pnts = 5; p.rshift = 0.3;
    Probe probe(box, p);
    probe.FillRegular(samples, box);
    const double expected[5][2] = {{1,1}, {1,0.4}, {1,1.6}, {-0.8,1}, {2.8,1}};
    for (int i = 0; i < 5; ++i) {
        Trial t(2);
        samples.RemoveTrial(t);
        assert(std::fabs(t.xvals(0) - expected[i][0]) < 1e-14);
        assert(std::fabs(t.xvals(1) - expected[i][1]) < 1e-14);
    }
    assert(samples.EmptyBox());

    nlopt_srand(42);
    p.det_pnts = 1; p.rnd_pnts = 4;
    Probe random_probe(box, p);
    random_probe.FillRandom(samples, box);
    random_probe.FillRegular(samples, box);
    Trial random_start(2);
    samples.RemoveTrial(random_start);
    assert(random_start.xvals(0) == 1 && random_start.xvals(1) == 1);
    samples.RemoveTrial(random_start);
    assert(std::fabs(random_start.xvals(0) - (-1.6514983269908032)) < 1e-14);
    assert(std::fabs(random_start.xvals(1) - 1.7323522915498704) < 1e-14);
    for (int i = 0; i < 3; ++i) samples.RemoveTrial(random_start);
    assert(samples.EmptyBox());
    p.det_pnts = 2;
    Probe short_probe(box, p);
    short_probe.FillRegular(samples, box);
    Trial start(2);
    samples.RemoveTrial(start);
    assert(start.xvals(0) == 1 && start.xvals(1) == 1);
    samples.RemoveTrial(start);
    assert(std::fabs(start.xvals(0) - 2.8) < 1e-14 && start.xvals(1) == 1);
    assert(samples.EmptyBox());

    TBox source(2), left(2), right(2);
    source.lb(0) = 0; source.ub(0) = 8;
    source.lb(1) = 0; source.ub(1) = 6;
    const double pts[3][3] = {{1,2,3}, {7,2,1}, {4,4,2}};
    for (int i = 0; i < 3; ++i) {
        Trial t(2);
        t.xvals(0) = pts[i][0]; t.xvals(1) = pts[i][1]; t.objval = pts[i][2];
        source.AddTrial(t);
    }
    assert(source.LowerBound(2) == -4);
    source.split(left, right);
    assert(left.ub(0) == 4 && right.lb(0) == 4);
    assert(left.NStationary() == 2 && right.NStationary() == 1);
    assert(left.minf == 2 && right.minf == 1);
    Trial t(2); left.RemoveTrial(t);
    assert(t.xvals(0) == 4 && t.xvals(1) == 4);
    right.RemoveTrial(t);
    assert(t.xvals(0) == 7 && t.objval == 1);

    TBox empty(2), a(2), b(2);
    empty.lb(0) = 0; empty.ub(0) = 4;
    empty.lb(1) = 0; empty.ub(1) = 4;
    empty.split(a, b);
    assert(a.ub(0) == 2 && b.lb(0) == 2);
    assert(a.NStationary() == 0 && b.NStationary() == 0);
    assert(a.minf == DBL_MAX && b.minf == DBL_MAX);

    Trial tie(2);
    tie.xvals(0) = 2; tie.xvals(1) = 1; tie.objval = 4;
    empty.AddTrial(tie);
    empty.AddTrial(tie);
    TBox c(2), d(2);
    empty.split(c, d);
    assert(c.ub(0) == 2 && d.lb(0) == 2);
    assert(c.NStationary() == 2 && d.NStationary() == 0);
    return 0;
}
