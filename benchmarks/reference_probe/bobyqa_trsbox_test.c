#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "bobyqa.c"

static void check(int kind)
{
    static const double expected[10][8] = {
        {0.5, 0.5, 5.5511151231257827e-17, -8.3266726846886741e-17, 0, 0, 0.5, 2.1176470588235294},
        {0.16626698926407013, 0.24971040883603862, -0.66746602147185974, -1.0011583646558455, 0, 0, 0.089999999999999969, 0},
        {0.1, 0.5, -0.8, 0, 1, 0, 0.26000000000000001, 4},
        {0.93527348905039664, 0.35392584064955995, -1.6875254005957045, -0.63745687636560255, 0, 0, 1.0000000000000002, 0},
        {0.26832815729997472, 0.53665631459994945, -0.060851449450088468, -0.12170289890017694, 0, 0, 0.35999999999999988, 0},
        {-2, 0.5, 1, 0, -1, 0, 0.25, 4},
        {0.6, 0.8, -1.04, 0.02, 1, 0, 1, 0},
        {0.9797958971132712, 0.2, -1.8397958971132713, -0.91414287202071021, 0, 1, 1, 0},
        {0, 0, 0, 0, 0, 0, 0, -1},
        {0, 0.5, -1, 0, 1, 0, 0.25, 4},
    };
    int n = 2, npt = 5;
    double xpt[] = {0, 1, 0, -1, 0, 0, 0, 1, 0, -1};
    double xopt[] = {0, 0}, grad[] = {-1, -2}, hq[] = {2, 0, 4};
    double pq[] = {0, 0, 0, 0, 0}, lower[] = {-2, -2}, upper[] = {2, 2};
    double delta = 1, xnew[2], d[2], gnew[2], xbdi[2], s[2], hs[2], hred[2];
    double dsq, crvmin;
    if (kind == 1) delta = 0.3;
    if (kind == 2) { upper[0] = 0.1; delta = 2; }
    if (kind == 3) { hq[0] = -1; hq[1] = 0.7; hq[2] = 2; }
    if (kind == 4) { pq[1] = 1.5; pq[2] = -0.5; delta = 0.6; }
    if (kind == 5) { xopt[0] = lower[0]; grad[0] = 1; }
    if (kind == 6) { hq[0] = -1; hq[1] = 0.7; hq[2] = 2; upper[0] = 0.6; }
    if (kind == 7) { hq[0] = -1; hq[1] = 0.7; hq[2] = 2; upper[1] = 0.2; }
    if (kind == 8) { grad[0] = 0; grad[1] = 0; }
    if (kind == 9) { lower[0] = 0; upper[0] = 0; }
    trsbox_(&n, &npt, xpt, xopt, grad, hq, pq, lower, upper, &delta,
            xnew, d, gnew, xbdi, s, hs, hred, &dsq, &crvmin);
    const double actual[] = {
        xnew[0], xnew[1], gnew[0], gnew[1], xbdi[0], xbdi[1], dsq, crvmin
    };
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(actual[i]) || fabs(actual[i] - expected[kind][i]) > 1e-12) {
            fprintf(stderr, "case %d output %d: %.17g != %.17g\n",
                    kind, i, actual[i], expected[kind][i]);
            assert(0);
        }
    }
}

int main(void)
{
    for (int i = 0; i < 10; ++i) check(i);
    return 0;
}
