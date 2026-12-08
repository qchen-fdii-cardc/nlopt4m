#include <assert.h>
#include <math.h>
#include "slsqp.c"

static void run(double sigma, double *z, const double *expected)
{
    int n = 3;
    double factors[] = {2, 0.5, -0.25, 1, 0.75, 3}, work[3];
    ldl_(&n, factors, z, &sigma, work);
    for (int i = 0; i < 6; ++i) assert(fabs(factors[i] - expected[i]) < 1e-12);
}

int main(void)
{
    double positive[] = {1, 2, -1}, negative[] = {0.5, -0.5, 1}, large[] = {4, 1, 2};
    const double a[] = {2.5, 0.8, -0.4, 1.9, 0.15789473684210531, 3.7401315789473681};
    const double b[] = {1.95, 0.53846153846153844, -0.30769230769230771,
                        0.88461538461538458, 1.0434782608695652, 2.339673913043478};
    const double c[] = {34, 0.26470588235294118, 0.45588235294117646,
                        1.1176470588235294, 0.35526315789473684, 4.4802631578947372};
    run(0.5, positive, a);
    run(-0.2, negative, b);
    run(2, large, c);
    {
        int n = 1;
        double factors[] = {1}, z[] = {1}, sigma = -2, work[1];
        ldl_(&n, factors, z, &sigma, work);
        assert(fabs(factors[0] - 1.11e-16) < 1e-30);
    }
    return 0;
}
