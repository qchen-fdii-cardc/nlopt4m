#include <assert.h>
#include <math.h>
#include "slsqp.c"

static void check(double a, double b)
{
    assert(isfinite(a) && fabs(a - b) < 1e-12);
}

int main(void)
{
    int mode = 1, pivot = 1, first = 2, last = 3, stride = 1;
    int inc = 1, width = 3, count = 2;
    double u[] = {3, 0, 4}, c[] = {1, 2, 3, 4, 5, 6}, up = 0;
    h12_(&mode, &pivot, &first, &last, u, &stride, &up, c,
         &inc, &width, &count);
    check(u[0], -5); check(up, 8);
    const double expected[] = {-3, 2, 1, -7.2, 5, 0.4};
    for (int i = 0; i < 6; ++i) check(c[i], expected[i]);
    mode = 2;
    h12_(&mode, &pivot, &first, &last, u, &stride, &up, c,
         &inc, &width, &count);
    for (int i = 0; i < 6; ++i) check(c[i], i + 1);

    mode = 1; pivot = 2; first = 3; last = 3; stride = 2;
    inc = 2; width = 1; count = 2; up = 0;
    double us[] = {99, 88, 3, 77, 4};
    double cs[] = {0, 0, 1, 2, 3, 4};
    h12_(&mode, &pivot, &first, &last, us, &stride, &up, cs,
         &inc, &width, &count);
    check(us[2], -5); check(up, 8);
    check(cs[2], -3); check(cs[4], 1);
    check(cs[3], -4.4); check(cs[5], 0.8);
    mode = 1; pivot = 1; first = 2; last = 3; stride = 1;
    inc = 1; width = 3; count = 1; up = 0;
    double alias[] = {3, 0, 4, 1, 2, 3};
    h12_(&mode, &pivot, &first, &last, alias, &stride, &up, alias + 3,
         &inc, &width, &count);
    check(alias[0], -5); check(alias[3], -3); check(alias[5], 1);
    return 0;
}
