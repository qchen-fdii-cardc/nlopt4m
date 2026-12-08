#include <assert.h>
#include <math.h>
#include "newuoa.c"

static void run(double radius, int mode, const double *expected)
{
    int n = 3, npt = 4;
    double points[] = {0, 0.4, -0.3, 0.7,
                       0.2, 0.5, 0, -0.1,
                       -0.4, 0.1, 0.3, 0.6};
    double center[] = {0.25, -0.5, 0.75};
    double gq[] = {-1, 2, -3}, hq[] = {2, 0.5, 4, -0.2, 0.3, 1.5};
    double pq[] = {0.2, -0.4, 0.1, 0.3};
    double step[3], d[3], g[3], hd[3], hs[3], crv;
    if (mode == 1) {
        hq[0] = -2; hq[2] = -1; hq[5] = -3;
    } else if (mode == 2) {
        for (int i = 0; i < 3; ++i) center[i] = gq[i] = 0;
    }
    nlopt_result ret = trsapp_(&n, &npt, center, points, gq, hq, pq,
                               &radius, step, d, g, hd, hs, &crv,
                               NULL, NULL, NULL);
    assert(ret == NLOPT_SUCCESS);
    for (int i = 0; i < 3; ++i)
        assert(isfinite(step[i]) && fabs(step[i] - expected[i]) < 1e-12);
    assert(isfinite(crv) && fabs(crv - expected[3]) < 1e-12);
}

int main(void)
{
    const double expected[][4] = {
        {0.21634513081159515, -0.094736545793289204, 0.55156121261857216, 0},
        {0.45656351608733775, -0.20945285857167761, 1.221545549551466, 1.5771342527137144},
        {0.1681194069420647, -0.27163659710830529, 0.50788721594549768, 0},
        {0, 0, 0, 0}
    };
    run(0.6, 0, expected[0]);
    run(3.0, 0, expected[1]);
    run(0.6, 1, expected[2]);
    run(0.6, 2, expected[3]);
    return 0;
}
