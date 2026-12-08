/* Tests fixed NLopt COBYLA setup helpers; compile against its source and build. */
#include <assert.h>
#include <math.h>

#include "cobyla.c"

static void check(const double *x, const double *lb, const double *ub,
                  const double *dx, unsigned n, double rel, const double *abs_tol,
                  const double *expected_scale, const double *expected_point,
                  const double *expected_lo, const double *expected_hi,
                  const double *expected_diag, double expected_end)
{
    double *scale = nlopt_compute_rescaling(n, dx);
    double *point = nlopt_new_rescaled(n, scale, x);
    double *lo = nlopt_new_rescaled(n, scale, lb);
    double *hi = nlopt_new_rescaled(n, scale, ub);
    assert(scale && point && lo && hi);
    nlopt_reorder_bounds(n, lo, hi);
    double rho = fabs(dx[0] / scale[0]), end = rel * rho;
    for (unsigned i = 0; i < n; ++i) {
        double d = rho;
        if (end < abs_tol[i] / fabs(scale[i])) end = abs_tol[i] / fabs(scale[i]);
        if (point[i] + d > hi[i]) {
            if (point[i] - d >= lo[i]) d = -d;
            else if (hi[i] - point[i] > point[i] - lo[i]) d = 0.5 * (hi[i] - point[i]);
            else d = 0.5 * (point[i] - lo[i]);
        }
        assert(scale[i] == expected_scale[i] && point[i] == expected_point[i]);
        assert(lo[i] == expected_lo[i] && hi[i] == expected_hi[i]);
        assert(d == expected_diag[i]);
    }
    assert(fabs(end - expected_end) < 1e-15);
    free(scale); free(point); free(lo); free(hi);
}

int main(void)
{
    const double x[] = {3.9, 4.75, 1}, lb[] = {0, 1, 0}, ub[] = {4, 5, 1};
    const double dx[] = {2, -1, 0.5}, tol[] = {0.01, 0.02, 0.03};
    const double scale[] = {1, -0.5, 0.25}, point[] = {3.9, -9.5, 4};
    const double lo[] = {0, -10, 0}, hi[] = {4, -2, 4}, diag[] = {-2, 2, -2};
    check(x, lb, ub, dx, 3, 0.05, tol, scale, point, lo, hi, diag, 0.12);
    const double x2[] = {1}, lb2[] = {0}, ub2[] = {1}, dx2[] = {3}, tol2[] = {0};
    const double scale2[] = {1}, point2[] = {1}, diag2[] = {0.5};
    check(x2, lb2, ub2, dx2, 1, 0, tol2, scale2, point2, lb2, ub2, diag2, 0);
    uint32_t seed = 1;
    const double expected[] = {
        0.26436568873803262, 0.59199194524250742, 0.16278250056150895,
        0.76959427409563086, 0.97407582325490094
    };
    for (int i = 0; i < 5; ++i) {
        double value = lcg_urand(&seed, 0.01, 1);
        assert(fabs(value - expected[i]) < 1e-15);
    }
    assert(seed == 4182499122U);
    return 0;
}
