#include <assert.h>
#include <math.h>

static void bobyqa_probe_rescue_setup(int, int, int, double *, double *,
                                      double *, double *, double *, double *,
                                      double *, double *, double *, double *,
                                      double *, double *, double);
#include "bobyqa-rescue-instrumented.c"

static void check_values(const double *values, const double *expected, int size)
{
    for (int i = 0; i < size; ++i)
        assert(isfinite(values[i]) && fabs(values[i] - expected[i]) < 1e-12);
}

static void bobyqa_probe_rescue_setup(int n, int npt, int best, double *base,
                                      double *points, double *point,
                                      double *hessian, double *implicit,
                                      double *bmat, double *zmat, double *lower,
                                      double *upper, double *aux, double *ids,
                                      double *distances, double increment)
{
    if (npt == 4) {
        const double expected_aux[] = {-0.3, -0.15, 0.3, 0.15};
        const double expected_bmat[] = {
            10, 10.0/3, 0, -40.0/3, 0, 0,
            -10.0/3, 0, 10.0/3, 0, 0, -0.045,
        };
        const double z = sqrt(2.0) / 0.045;
        const double expected_zmat[] = {z, z, 0, -2*z};
        const double expected_ids[] = {0, 1 + 0.5/3, 2 + 0.5/3, 1.5/3};
        assert(n == 2 && best == 1);
        check_values(aux, expected_aux, 4);
        check_values(bmat, expected_bmat, 12);
        check_values(zmat, expected_zmat, 4);
        check_values(ids, expected_ids, 4);
        return;
    }
    const double expected_base[] = {-0.5, 0.5};
    const double expected_points[] = {0.5, 0, 0.5, 1, 0.5, 0, -0.5, -0.5, 0, -0.5, -1, 0};
    const double expected_point[] = {0, 0};
    const double expected_hessian[] = {1.9625, 0.8375, 4.3625};
    const double expected_implicit[] = {0.2, -0.1, 0.3, 0, -0.4, 0.05};
    const double expected_bmat[] = {
        0, 1.6666666666666667, 0, -1.6666666666666667, 0, 0, 0, 0,
        0, 0, 1.6666666666666667, 0, -1.6666666666666667, 0, 0, 0,
    };
    const double expected_zmat[] = {
        0, -7.8567420131838617, 0, -7.8567420131838617, 0, 15.713484026367725,
        0, 0, -7.8567420131838617, 0, -7.8567420131838617, 15.713484026367725,
        11.111111111111111, -11.111111111111111, -11.111111111111111, 0, 0, 11.111111111111111,
    };
    const double expected_lower[] = {-1.5, -2.5}, expected_upper[] = {2.5, 1.5};
    const double expected_aux[] = {0.3, -0.3, 0.3, -0.3};
    const double expected_ids[] = {1 + 2.5/3, 1 + 0.5/3, 2 + 0.5/3,
                                   1.5/3, 2.5/3, 0};
    const double expected_distances[] = {0.5, 0.25, 0.25, 1.25, 1.25, 0};
    assert(n == 2 && npt == 6 && best == 6);
    check_values(base, expected_base, n);
    check_values(points, expected_points, n*npt);
    check_values(point, expected_point, n);
    check_values(hessian, expected_hessian, n*(n+1)/2);
    check_values(implicit, expected_implicit, npt);
    check_values(bmat, expected_bmat, n*(npt+n));
    check_values(zmat, expected_zmat, npt*(npt-n-1));
    check_values(lower, expected_lower, n);
    check_values(upper, expected_upper, n);
    check_values(aux, expected_aux, 2*n);
    check_values(ids, expected_ids, npt);
    check_values(distances, expected_distances, npt);
    assert(fabs(increment - 1.25) < 1e-12);
}

static double unused_objective(int n, const double *x, void *data)
{
    (void)n; (void)x; (void)data;
    assert(0);
    return 0;
}

int main(void)
{
    int n = 2, npt = 6, ndim = 8, best = 6;
    double lo[] = {-2, -2}, hi[] = {2, 2}, base[] = {0, 0};
    double points[] = {0, -0.5, 0, 0.5, 0, -0.5, 0, 0, 0.5, 0, -0.5, 0.5};
    double values[] = {0.41, 0.36, 0.11, 0.96, 1.71, -0.19};
    double point[] = {-0.5, 0.5}, gradient[] = {0.1, -0.1};
    double hessian[] = {2, 1, 4}, implicit[] = {0.2, -0.1, 0.3, 0, -0.4, 0.05};
    double bmat[16] = {0}, zmat[18] = {0}, sl[] = {-2, -2}, su[] = {2, 2};
    double vlag[8] = {0}, aux[4] = {0}, ids[6] = {0}, work[100] = {0};
    double radius = 0.3;
    int evaluations = 0, force = 0;
    nlopt_stopping stop = {0};
    stop.n = n; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = 20; stop.force_stop = &force;
    assert(rescue_(&n, &npt, lo, hi, &stop, unused_objective, NULL,
                   base, points, values, point, gradient, hessian, implicit,
                   bmat, zmat, &ndim, sl, su, &radius, &best, vlag, aux, ids,
                   work) == NLOPT_SUCCESS);
    npt = 4; ndim = 6; best = 1;
    double bound_lo[] = {-1, -0.1}, bound_hi[] = {0, 1};
    double bound_base[] = {0, 0};
    double bound_points[] = {0, -0.2, 0, -0.4, 0, 0, 0.2, 0};
    double bound_values[] = {0, 1, 1, 1}, bound_point[] = {0, 0};
    double bound_gradient[] = {0, 0}, bound_hessian[] = {0, 0, 0};
    double bound_implicit[] = {0, 0, 0, 0};
    double bound_bmat[12] = {0}, bound_zmat[4] = {0};
    double bound_sl[] = {-1, -0.1}, bound_su[] = {0, 1};
    assert(rescue_(&n, &npt, bound_lo, bound_hi, &stop, unused_objective, NULL,
                   bound_base, bound_points, bound_values, bound_point,
                   bound_gradient, bound_hessian, bound_implicit, bound_bmat,
                   bound_zmat, &ndim, bound_sl, bound_su, &radius, &best, vlag,
                   aux, ids, work) == NLOPT_SUCCESS);
    return 0;
}
