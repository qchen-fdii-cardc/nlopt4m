/* Compile against the pinned NLopt source and build, not a system NLopt. */
#include <assert.h>
#include <float.h>
#include <math.h>

#include "praxis.c"

static void check(int n, double *a, const double *expected_q,
                  const double *expected_v)
{
    double q[4] = {0}, work[4] = {0};
    double tolerance = DBL_EPSILON * DBL_EPSILON;
    tolerance *= tolerance;
    minfit_(n, n, DBL_EPSILON, &tolerance, a, q, work);
    for (int i = 0; i < n; ++i) {
        assert(fabs(q[i] - expected_q[i]) < 1e-12);
        for (int j = 0; j < n; ++j)
            assert(fabs(a[i + j * n] - expected_v[i + j * n]) < 1e-12);
    }
}

int main(void)
{
    double a[] = {3, 1, 0, 2};
    const double aq[] = {3.2566165379829402, 1.8424029756098443};
    const double av[] = {
        -0.95709202648905289, -0.28978414868843005,
        0.28978414868843005, -0.95709202648905289
    };
    double b[] = {1, 2, 3, 2, 4, 6, 0, 1, 1};
    const double bq[] = {
        8.4729605414132916, 4.3640626385682463e-18, 0.45709918360618296
    };
    const double bv[] = {
        -0.44158327477227821, -0.88316654954455598, -0.15818045772773046,
        -0.89442719099991619, 0.44721359549995821, -2.7069566609497861e-17,
        0.070740451238247459, 0.14148090247649481, -0.98741022011778135
    };
    double dense[] = {2, -1, 0, 4, 3, 5, 1, -2, -1, 2, 6, 1, 4, 0, -3, 3};
    const double dense_q[] = {
        0.063323592410963261, 8.0198281866858938,
        5.5255094454918163, 6.4145998586399182
    };
    const double dense_v[] = {
        -0.66620682170518208, -0.26325091260342126, 0.3436859015212162, 0.60724577299681104,
        -0.32675000507677876, 0.30698543572467596, 0.66233357660009307, -0.60025711969404105,
        0.64088728598770683, -0.3733100426249773, 0.64758047762739634, 0.17476448074629752,
        -0.19663771651215906, -0.83492425485293831, -0.15438186227517986, -0.49030739103504928
    };
    double zero[] = {0, 0, 0, 0};
    const double zero_q[] = {0, 0}, identity[] = {1, 0, 0, 1};
    double scalar[] = {-3};
    const double scalar_q[] = {-3}, scalar_v[] = {1};
    double tiny[] = {1e-20, 0, 0, 2e-20};
    double tiny_q[2], tiny_work[2];
    double tolerance = DBL_EPSILON * DBL_EPSILON;
    check(2, a, aq, av);
    check(3, b, bq, bv);
    check(4, dense, dense_q, dense_v);
    check(2, zero, zero_q, identity);
    check(1, scalar, scalar_q, scalar_v);
    tolerance *= tolerance;
    minfit_(2, 2, DBL_EPSILON, &tolerance, tiny, tiny_q, tiny_work);
    assert(fabs(tiny_q[0] / 1e-20 - 1) < 1e-12);
    assert(fabs(tiny_q[1] / 2e-20 - 1) < 1e-12);
    assert(tiny[0] == -1 && tiny[1] == 0 && tiny[2] == 0 && tiny[3] == -1);
    return 0;
}
