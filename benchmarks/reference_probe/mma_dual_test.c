#include <assert.h>
#include <math.h>

#include "mma.c"

static void check(int inactive, int fixed, const double expected[8])
{
    const unsigned n = 2, m = 2;
    double x[] = {0.2, 0.7}, lb[] = {-1, 0}, ub[] = {1, 2};
    double sigma[] = {0.5, fixed ? 0 : 1.2};
    double dfdx[] = {1.5, -0.4}, dfcdx[] = {0.8, 0.2, -1, 1.2};
    double fcval[] = {inactive ? NAN : 0.4, -0.3}, rhoc[] = {0.7, 1.4};
    double y[] = {0.6, 0.3}, xcur[2], gcval[2], grad[2];
    dual_data d = {0, n, x, lb, ub, sigma, dfdx, dfcdx,
                   3.2, 1.2, fcval, rhoc, xcur, 0, 0, gcval};
    double val = dual_func(m, y, grad, &d);
    const double actual[] = {val, xcur[0], xcur[1], grad[0], grad[1],
                             d.gval, d.wval, gcval[1]};
    for (int i = 0; i < 8; ++i) assert(fabs(actual[i] - expected[i]) < 1e-12);
    assert(d.count == 1 && fabs(gcval[0] + grad[0]) < 1e-12);
}

int main(void)
{
    const double normal[] = {
        -3.2638770165701234, 0.098794567984071407, 0.67223948658757371,
        -0.34237798300667804, 0.17539109971342262, 3.1110675566801427,
        0.021627938853714036, -0.17539109971342262
    };
    const double inactive[] = {
        -3.0553058089312914, 0.10940061450825181, 0.71672798868298926,
        0, 0.14509444747137706, 3.0988341431727044,
        0.017070978471447309, -0.14509444747137706
    };
    const double fixed[] = {
        -3.2649874371066203, 0.098794567984071407, 0.7,
        -0.3476171386982071, 0.14320652510981333, 3.0993791114206397,
        0.02136021011998725, -0.14320652510981333
    };
    check(0, 0, normal);
    check(1, 0, inactive);
    check(0, 1, fixed);
    return 0;
}
