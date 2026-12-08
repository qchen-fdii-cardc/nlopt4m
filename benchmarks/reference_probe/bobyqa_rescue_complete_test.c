#include <assert.h>
#include <math.h>
#include "bobyqa.c"

static int samples;
static int all_duplicate;

static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 2);
    ++samples;
    if (!all_duplicate) {
        assert(fabs(x[0] + 0.5) < 1e-12 && fabs(x[1] - 0.2) < 1e-12);
    } else {
        const double expected[][2] = {{-0.2, 0.8}, {-0.2, 0.5}, {-0.5, 0.8},
                                      {-0.8, 0.5}, {-0.5, 0.2}};
        assert(samples <= 5 && fabs(x[0] - expected[samples-1][0]) < 1e-12);
        assert(fabs(x[1] - expected[samples-1][1]) < 1e-12);
    }
    return x[0]*x[0] + x[1]*x[1] - 1;
}

static void check_values(const double *values, const double *expected, int size)
{
    for (int i = 0; i < size; ++i)
        assert(isfinite(values[i]) && fabs(values[i] - expected[i]) < 1e-10);
}

static void run(int maxeval, double target)
{
    const double expected_base[] = {-0.5, 0.5};
    const double expected_points[] = {0.5, 0, 0.5, 1, 0.5, 0,
                                      -0.5, -0.3, 0, -0.5, -1, 0};
    const double expected_values[] = {0.41, -0.71, 0.11, 0.96, 1.71, -0.19};
    const double full_gradient[] = {1.3157291666666679, 2.331458333333333};
    const double early_gradient[] = {0.1, -0.1};
    const double full_hessian[] = {1.9875, 0.8375, -0.039125000000006516};
    const double early_hessian[] = {1.9875, 0.8375, 4.3375};
    const double full_implicit[] = {50.774333333333452, 0, -24.987166666666724,
                                    -9.7258333333333571, -6.2355000000000231,
                                    38.953333333333426};
    const double early_implicit[] = {0.2, 0, 0.3, 0, -0.4, 0.05};
    int n = 2, npt = 6, ndim = 8, best = 6;
    double lo[] = {-2, -2}, hi[] = {2, 2}, base[] = {0, 0};
    double points[] = {0, 0, 0, 0.5, 0, -0.5, 0, 0, 0.5, 0, -0.5, 0.5};
    double values[] = {0.41, 0.41, 0.11, 0.96, 1.71, -0.19};
    double point[] = {-0.5, 0.5}, gradient[] = {0.1, -0.1};
    double hessian[] = {2, 1, 4}, implicit[] = {0.2, -0.1, 0.3, 0, -0.4, 0.05};
    double bmat[16] = {0}, zmat[18] = {0}, sl[] = {-2, -2}, su[] = {2, 2};
    double vlag[8] = {0}, aux[4] = {0}, ids[6] = {0}, work[100] = {0};
    double radius = 0.3;
    int evaluations = 6, force = 0;
    nlopt_stopping stop = {0};
    stop.n = n; stop.minf_max = target; stop.nevals_p = &evaluations;
    stop.maxeval = maxeval; stop.force_stop = &force;
    samples = 0;
    nlopt_result result = rescue_(&n, &npt, lo, hi, &stop, objective, NULL,
                                   base, points, values, point, gradient, hessian,
                                   implicit, bmat, zmat, &ndim, sl, su, &radius,
                                   &best, vlag, aux, ids, work);
    int expected_result = target > -1 ? NLOPT_MINF_MAX_REACHED :
                          maxeval == 7 ? NLOPT_MAXEVAL_REACHED : NLOPT_SUCCESS;
    assert(result == expected_result && evaluations == 7 && best == 2);
    assert(samples == 1);
    check_values(base, expected_base, n);
    check_values(points, expected_points, n*npt);
    check_values(values, expected_values, npt);
    check_values(gradient, result == NLOPT_SUCCESS ? full_gradient : early_gradient, n);
    check_values(hessian, result == NLOPT_SUCCESS ? full_hessian : early_hessian, 3);
    check_values(implicit, result == NLOPT_SUCCESS ? full_implicit : early_implicit, npt);
}

static void run_duplicates(void)
{
    const double expected_gradient[] = {-1, 1};
    const double expected_hessian[] = {-12.114236111111106, -4.4569444444444413,
                                        -8.7315972222222165};
    const double expected_implicit[] = {87.793209876543159, -7.5115740740740486,
                                        -45.096450617283949, 0, 0,
                                        202.93580246913575};
    const double expected_values[] = {-0.32, -0.71, -0.11, -0.11, -0.71, -0.19};
    int n = 2, npt = 6, ndim = 8, best = 6;
    double lo[] = {-2, -2}, hi[] = {2, 2}, base[] = {0, 0};
    double points[] = {-0.5,-0.5,-0.5,-0.5,-0.5,-0.5, 0.5,0.5,0.5,0.5,0.5,0.5};
    double values[] = {-0.19,-0.19,-0.19,-0.19,-0.19,-0.19};
    double point[] = {-0.5, 0.5}, gradient[] = {0.1, -0.1};
    double hessian[] = {2, 1, 4}, implicit[] = {0.2, -0.1, 0.3, 0, -0.4, 0.05};
    double bmat[16] = {0}, zmat[18] = {0}, sl[] = {-2, -2}, su[] = {2, 2};
    double vlag[8] = {0}, aux[4] = {0}, ids[6] = {0}, work[100] = {0};
    double radius = 0.3;
    int evaluations = 6, force = 0;
    nlopt_stopping stop = {0};
    stop.n = n; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = 100; stop.force_stop = &force;
    samples = 0; all_duplicate = 1;
    nlopt_result result = rescue_(&n, &npt, lo, hi, &stop, objective, NULL,
                                   base, points, values, point, gradient, hessian,
                                   implicit, bmat, zmat, &ndim, sl, su, &radius,
                                   &best, vlag, aux, ids, work);
    assert(result == NLOPT_SUCCESS && evaluations == 11 && best == 2 && samples == 5);
    check_values(gradient, expected_gradient, n);
    check_values(hessian, expected_hessian, 3);
    check_values(implicit, expected_implicit, npt);
    check_values(values, expected_values, npt);
}

int main(void)
{
    run(100, -HUGE_VAL);
    run(7, -HUGE_VAL);
    run(100, -0.5);
    run_duplicates();
    return 0;
}
