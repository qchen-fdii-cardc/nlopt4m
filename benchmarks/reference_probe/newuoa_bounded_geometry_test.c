#include <assert.h>
#include <math.h>
#include "newuoa.c"

static void run(int idz, int knew, int mode, const double *expected)
{
    int n = 2, npt = 5, ndim = 7;
    double radius = 0.6;
    double points[] = {0, 0.4, -0.3, 0.7, -0.2,
                       0.2, 0.5, 0, -0.1, 0.8};
    double center[] = {0.25, -0.5}, base[] = {0, 0};
    double lb[] = {-2, -2}, ub[] = {2, 2};
    double bmat[] = {0.2, -0.1, 0.3, 0.5, 0.7, 0.4, -0.2,
                     -0.4, 0.9, 0.8, -0.6, 0.1, -0.2, 0.6};
    double zmat[] = {0.5, -0.7, 0.3, 0.1, 0.9,
                     0.4, 0.6, -0.8, 0.2, -0.5};
    double d[2], alpha, hcol[5], gc[2], gd[2], s[2], w[2];
    if (mode == 1) lb[1] = -0.7;
    if (mode == 2) lb[0] = ub[0] = center[0];
    nlopt_result ret = biglag_(&n, &npt, center, points, bmat, zmat, &idz,
                               &ndim, &knew, &radius, d, &alpha, hcol, gc,
                               gd, s, w, base, lb, ub);
    assert(ret == NLOPT_XTOL_REACHED);
    for (int i = 0; i < 2; ++i)
        assert(isfinite(d[i]) && fabs(d[i] - expected[i]) < 1e-12);
    assert(isfinite(alpha) && fabs(alpha - expected[2]) < 1e-12);
}

int main(void)
{
    const double expected[][3] = {
        {-0.39963986203617008, -0.44753545866178435, 0.73000000000000009},
        {-0.2472734918898975, -0.54667707863879478, 0.55000000000000016},
        {-0.5656854266983109, -0.19999999999999996, -0.73000000000000009},
        {0, -0.59999999999999998, 0.41000000000000003}
    };
    run(1, 3, 0, expected[0]);
    run(2, 3, 0, expected[1]);
    run(3, 3, 1, expected[2]);
    run(1, 1, 2, expected[3]);
    return 0;
}
