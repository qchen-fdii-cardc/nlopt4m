#include <assert.h>
#include <math.h>
#include "newuoa.c"

static void run(double radius, int mode, const double *expected)
{
    int n = 3, npt = 4;
    double points[] = {0, 0.4, -0.3, 0.7,
                       0.2, 0.5, 0, -0.1,
                       -0.4, 0.1, 0.3, 0.6};
    double center[] = {0.25, -0.5, 0.75}, base[] = {0, 0, 0};
    double gq[] = {-1, 2, -3}, hq[] = {2, 0.5, 4, -0.2, 0.3, 1.5};
    double pq[] = {0.2, -0.4, 0.1, 0.3};
    double lb[] = {-2, -2, -2}, ub[] = {2, 2, 2};
    double step[3], d[3], g[3], hd[3], hs[3], crv;
    if (mode == 1) ub[2] = 0.9;
    if (mode == 2) {
        lb[1] = -0.5; ub[1] = -0.5;
    }
    if (mode == 3)
        for (int i = 0; i < 3; ++i) lb[i] = ub[i] = center[i];
    nlopt_result ret = trsapp_(&n, &npt, center, points, gq, hq, pq,
                               &radius, step, d, g, hd, hs, &crv,
                               base, lb, ub);
    assert(ret == NLOPT_XTOL_REACHED);
    for (int i = 0; i < 3; ++i)
        assert(isfinite(step[i]) && fabs(step[i] - expected[i]) < 1e-12);
    assert(isfinite(crv) && fabs(crv - expected[3]) < 1e-12);
}

int main(void)
{
    const double expected[][4] = {
        {0.21159414244923949, -0.094640675202105784, 0.55341766203029075, 0},
        {0.45626654662041438, -0.20746996675042156, 1.2220109409161599, 1.5761672156007862},
        {0.39141323588628202, -0.13342468031135479, 0.15000000000000002, 1.8810405771218803},
        {0.20765968188444336, 0, 0.56291869808128814, 0},
        {0, 0, 0, 1e16}
    };
    run(0.6, 0, expected[0]);
    run(3.0, 0, expected[1]);
    run(0.6, 1, expected[2]);
    run(0.6, 2, expected[3]);
    run(0.6, 3, expected[4]);
    return 0;
}
