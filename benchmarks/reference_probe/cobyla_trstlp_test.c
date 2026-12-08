/* Tests NLopt's static TRSTLP; compile against the pinned source and build. */
#include <assert.h>
#include <math.h>

#include "cobyla.c"

static void check(int n, int m, double *a, double *b, double rho,
                  const double *expected, int expected_full)
{
    double dx[3] = {0}, z[9] = {0}, diag[3] = {0}, current[5] = {0};
    double direction[3] = {0}, trial[3] = {0}, multipliers[5] = {0};
    int active[5] = {0}, full = -1;
    nlopt_result result = trstlp(&n, &m, a, b, &rho, dx, &full, active, z,
                                 diag, current, direction, trial, multipliers);
    assert(result == NLOPT_SUCCESS);
    assert(full == expected_full);
    for (int i = 0; i < n; ++i) assert(fabs(dx[i] - expected[i]) < 1e-12);
}

int main(void)
{
    double a0[] = {-1, -2}, b0[] = {0};
    double a1[] = {1, 0, 0, 1, -1, -1}, b1[] = {0.5, 0.25, 0};
    double a2[] = {1, 0, 0, 1, -1, 0}, b2[] = {1.2, 0.5, 0};
    double a3[] = {1, 0, -1, 0, 0, 1, 1, 1}, b3[] = {0, 0, 0, 0};
    double a4[] = {1, 0, -1, 0, 0, 1}, b4[] = {0.8, 0.8, 0};
    double a5[] = {1, 1, 0, 0, 1, 1, -1, 0, 1, 2, -1, 1};
    double b5[] = {0.7, 0.9, -0.4, 0};
    const double e0[] = {-0.44721359549995804, -0.89442719099991608};
    const double e1[] = {0.5, 0.25};
    const double e2[] = {0.96441028637222537, 0.26441028637222541};
    const double e3[] = {0, 1};
    const double e4[] = {0, 1};
    const double e5[] = {0.62981478758970622, 0.13509260620514688,
                         0.76490739379485295};
    check(2, 0, a0, b0, 1, e0, 1);
    check(2, 2, a1, b1, 1, e1, 0);
    check(2, 2, a2, b2, 1, e2, 1);
    check(2, 3, a3, b3, 1, e3, 1);
    check(2, 2, a4, b4, 1, e4, 1);
    check(3, 3, a5, b5, 1, e5, 1);
    return 0;
}
