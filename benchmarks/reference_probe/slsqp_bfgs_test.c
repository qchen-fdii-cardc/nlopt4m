#include <assert.h>
#include <math.h>
#include "slsqp.c"

static void check(double u0, double u1, double h1, const double *expected)
{
    int n = 2;
    double factors[] = {1, 0, 1}, u[] = {u0, u1}, v[] = {1, 0}, work[2];
    double positive = 1 / h1, negative = -1;
    ldl_(&n, factors, u, &positive, work);
    ldl_(&n, factors, v, &negative, work);
    for (int i = 0; i < 3; ++i) assert(fabs(factors[i] - expected[i]) < 1e-12);
}

int main(void)
{
    const double normal[] = {2, 0.5, 1}, damped[] = {0.2, 2, 1};
    check(2, 1, 2, normal);
    check(0.2, 0.4, 0.2, damped);
    {
        int n = 3;
        double factors[] = {2, 0.5, -0.25, 1, 0.75, 3};
        double u[] = {3, 0, -1}, v[] = {4.5, 3.5, -3.1875}, work[3];
        double positive = 0.25, negative = -1 / 14.6875;
        const double expected[] = {2.8712765957446806, -0.025194516487588026,
                                   -0.095220452019266377, 0.66413486476472749,
                                   1.8861924686192477, 0.85690376569037596};
        ldl_(&n, factors, u, &positive, work);
        ldl_(&n, factors, v, &negative, work);
        for (int i = 0; i < 6; ++i) assert(fabs(factors[i] - expected[i]) < 1e-12);
    }
    return 0;
}
