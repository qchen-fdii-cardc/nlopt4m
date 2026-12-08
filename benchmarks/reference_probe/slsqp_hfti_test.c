#include <assert.h>
#include <math.h>
#include "slsqp.c"

static void check(int m, int n, double *a, double *b, int expected_rank,
                  const double *expected, double expected_norm)
{
    int mda = m, mdb = m > n ? m : n, nb = 1, rank;
    double tau = sqrt(2.22e-16), norm, h[3], g[3];
    int pivots[3];
    hfti_(a, &mda, &m, &n, b, &mdb, &nb, &tau, &rank, &norm, h, g, pivots);
    assert(rank == expected_rank && fabs(norm - expected_norm) < 1e-12);
    for (int i = 0; i < n; ++i) assert(fabs(b[i] - expected[i]) < 1e-12);
}

int main(void)
{
    {
        double a[] = {1, 0, 1, 0, 1, 1}, b[] = {1, 2, 4};
        const double x[] = {4.0 / 3, 7.0 / 3};
        check(3, 2, a, b, 2, x, sqrt(1.0 / 3));
    }
    {
        double a[] = {1, 0, 2, 0}, b[] = {3, 1};
        const double x[] = {0.6, 1.2};
        check(2, 2, a, b, 1, x, 1);
    }
    {
        double a[] = {1, 0, 0, 1, 1, 1}, b[] = {1, 2, 0};
        const double x[] = {0, 1, 1};
        check(2, 3, a, b, 2, x, 0);
    }
    {
        double a[] = {0, 0}, b[] = {1, 2};
        const double x[] = {0};
        check(2, 1, a, b, 0, x, sqrt(5));
    }
    {
        double a[] = {1, 0, 0, 1e-9}, b[] = {1, 1};
        const double x[] = {1, 0};
        check(2, 2, a, b, 1, x, 1);
    }
    return 0;
}
