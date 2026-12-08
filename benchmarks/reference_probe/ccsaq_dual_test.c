#include <assert.h>
#include <math.h>

#include "ccsa_quadratic.c"

static void check(int kind)
{
    static const double expected[][8] = {
        {-3.1748000000000007, -0.0058823529411764497, 0.64352941176470591,
         -0.28411764705882359, 0.041647058823529343, 3.0168235294117651,
         0.085882352941176465, -0.041647058823529343},
        {-3.1770588235294124, -0.0058823529411764497, 0.69999999999999996,
         -0.29463667820069206, -0.024567474048442894, 2.9929065743944641,
         0.084775086505190306, 0.024567474048442894},
        {-27.653982443820226, -0.086165730337078639, 0.30359550561797749,
         -0.24462657709727309, 0.18383954243466732, 3.1913247340929178,
         0.21834294320477213, -0.18383954243466732},
        {6.6294588235294114, 0.10000000000000001, 0.64352941176470591,
         -0.32348096885813149, 0.23821453287197222, -6.7520830449827001,
         0.02110726643598616, -0.23821453287197222}
    };
    const unsigned n = 2, m = 2;
    double x[] = {0.2, 0.7}, lb[] = {-1, 0}, ub[] = {1, 2};
    double sigma[] = {0.5, kind == 1 ? 0 : 1.2};
    double dfdx[] = {1.5, -0.4}, dfcdx[] = {0.8, 0.2, -1, 1.2};
    double fcval[] = {0.4, -0.3}, rhoc[] = {0.7, 1.4};
    double y[] = {0.6, 0.3}, xcur[2], gcval[2], grad[2];
    if (kind == 2) { y[0] = 100; y[1] = 0; }
    if (kind == 3) { lb[0] = 0.1; dfdx[0] = 100; }
    dual_data d = {0, n, x, lb, ub, sigma, dfdx, dfcdx,
                   3.2, 1.2, fcval, rhoc, xcur, 0, 0, gcval,
                   NULL, NULL, NULL, NULL, NULL};
    double val = dual_func(m, y, grad, &d);
    const double actual[] = {val, xcur[0], xcur[1], grad[0], grad[1],
                             d.gval, d.wval, gcval[1]};
    for (int i = 0; i < 8; ++i)
        assert(fabs(actual[i] - expected[kind][i]) < 1e-12);
    assert(d.count == 1 && fabs(gcval[0] + grad[0]) < 1e-12);
}

int main(void)
{
    check(0);
    check(1);
    check(2);
    check(3);
    return 0;
}
