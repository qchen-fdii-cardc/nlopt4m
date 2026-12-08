#include <assert.h>
#include <math.h>
#include "bobyqa.c"

static void check_values(const double *values, const double *expected, int size)
{
    for (int i = 0; i < size; ++i)
        assert(isfinite(values[i]) && fabs(values[i] - expected[i]) < 1e-10);
}

static double unused_objective(int n, const double *x, void *data)
{
    (void)n; (void)x; (void)data;
    assert(0);
    return 0;
}

static void run(int singular)
{
    const double regular_ids[] = {0, 0, 0, 0, 0, 0};
    const double singular_ids[] = {0, 2.5/3, 0, 0, 0, 0};
    const double regular_distances[] = {0, 0, 0, 0, 0, 0};
    const double singular_distances[] = {0, -3, 0, 0, 0, 0};
    const double regular_bmat[] = {
        2, -1, 2, -1, 0, -2, 0, 0, -2, -2, 1, 0, 1, 2, 0, 0,
    };
    const double singular_bmat[] = {
        2.4, -1.6666666666666683, 1.8, -1, -0.2, -1.3333333333333308, 0, 0,
        -1.2, -3.333333333333333, 0.6, 0, 0.6, 3.3333333333333344, 0, 0,
    };
    const double regular_zmat[] = {
        -5.6568542494923397, 0, 2.8284271247461774, 0, 2.8284271247461863, 0,
        5.9033205788902201, -3.0807954271083329, -0.25827027532644076,
        -2.8225251517818903, 0, 0.25827027532644564,
        -3.6264040236646373, 3.8090286867268852, 3.9916533497891313,
        -0.18262466306224709, 0, -3.9916533497891327,
    };
    const double singular_zmat[] = {
        -8.1247417541377089, 2.6726124191242562, 4.0623708770688545,
        0.53452248382485412, 2.9933259094191511, -2.1380899352994067,
        -6.2458917698550751, 5.9862764138037932, 0.93763992670947971,
        2.6541259215727973, 0, -3.3321504922310021,
        2.1017629333081591, -4.8670632029331564, -3.7387129102116292,
        0.81847498845173428, 0, 5.685538191384893,
    };
    int n = 2, npt = 6, ndim = 8, best = 6;
    double lo[] = {-2, -2}, hi[] = {2, 2}, base[] = {0, 0};
    double points[] = {0, -0.5, 0, 0.5, 0, -0.5, 0, 0, 0.5, 0, -0.5, 0.5};
    double values[] = {0.41, 0.36, 0.11, 0.96, 1.71, -0.19};
    double point[] = {-0.5, 0.5}, gradient[] = {0.1, -0.1};
    double hessian[] = {2, 1, 4}, implicit[] = {0.2, -0.1, 0.3, 0, -0.4, 0.05};
    double bmat[16] = {0}, zmat[18] = {0}, sl[] = {-2, -2}, su[] = {2, 2};
    double vlag[8] = {0}, aux[4] = {0}, ids[6] = {0}, work[100] = {0};
    double radius = 0.3;
    int evaluations = 1, force = 0;
    nlopt_stopping stop = {0};
    stop.n = n; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = 1; stop.force_stop = &force;
    if (singular) {
        points[1] = points[0]; points[7] = points[6];
    }
    nlopt_result result = rescue_(&n, &npt, lo, hi, &stop, unused_objective, NULL,
                                   base, points, values, point, gradient, hessian,
                                   implicit, bmat, zmat, &ndim, sl, su, &radius,
                                   &best, vlag, aux, ids, work);
    assert(result == (singular ? NLOPT_MAXEVAL_REACHED : NLOPT_SUCCESS));
    check_values(ids, singular ? singular_ids : regular_ids, npt);
    check_values(work + ndim, singular ? singular_distances : regular_distances, npt);
    check_values(bmat, singular ? singular_bmat : regular_bmat, n*ndim);
    check_values(zmat, singular ? singular_zmat : regular_zmat, npt*(npt-n-1));
}

int main(void)
{
    run(0);
    run(1);
    return 0;
}
