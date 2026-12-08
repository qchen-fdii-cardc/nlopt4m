/* Adapted from the default scbd=1 axis update in NLopt 2.11.0 praxis.c.
 * The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES. */
#include <assert.h>
#include <float.h>
#include <math.h>

#include "praxis.c"

static void check(int n, double *v, double *d, const double *expected_v,
                  const double *expected_d, int expected_ill)
{
    double e[3], dn = 0;
    const double small = DBL_EPSILON * DBL_EPSILON;
    const double very_small = small * small;
    const double large = 1 / small, very_large = 1 / very_small;
    for (int i = 0; i < n; ++i) {
        d[i] = 1 / sqrt(d[i]);
        if (dn < d[i]) dn = d[i];
    }
    for (int j = 0; j < n; ++j) {
        double scale = d[j] / dn;
        for (int i = 0; i < n; ++i) v[i + j * n] *= scale;
    }
    for (int i = 1; i < n; ++i)
        for (int j = 0; j < i; ++j) {
            double s = v[i + j * n];
            v[i + j * n] = v[j + i * n];
            v[j + i * n] = s;
        }
    double tolerance = very_small;
    minfit_(n, n, DBL_EPSILON, &tolerance, v, d, e);
    for (int i = 0; i < n; ++i) {
        double value = dn * d[i];
        d[i] = value > large ? very_small :
               value < small ? very_large : 1 / (value * value);
    }
    sort_(n, n, d, v);
    for (int i = 0; i < n; ++i) {
        assert(fabs(d[i] / expected_d[i] - 1) < 1e-12);
        for (int j = 0; j < n; ++j)
            assert(fabs(v[j + i * n] - expected_v[j + i * n]) < 1e-12);
    }
    assert((sqrt(DBL_EPSILON) * d[0] > fmax(d[n - 1], small)) == expected_ill);
}

int main(void)
{
    double a[] = {1, 0.3, 0.2, 1};
    double da[] = {2, 7};
    double b[] = {1, .2, -.1, .4, 1, .2, -.3, .1, 1};
    double db[] = {0.0001, 1, 100000000};
    const double av[] = {0.40937307903037551, -0.91236707643644721,
                         -0.91236707643644721, -0.40937307903037551};
    const double ad[] = {9.2821791331697003, 1.7069562221947188};
    const double bv[] = {
        -0.14567535180832988, 0.2497291773413268, -0.95729516339525278,
        0.16252315386278648, -0.94843100875390363, -0.27214857356331362,
        -0.97589185688477409, -0.19522796833055883, 0.097576247353082513
    };
    const double bd[] = {126639207.39639178, 1.1368904706755276, 9.5235189133627385e-05};
    check(2, a, da, av, ad, 0);
    check(3, b, db, bv, bd, 1);
    return 0;
}
