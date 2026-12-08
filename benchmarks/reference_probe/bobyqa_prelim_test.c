#include <assert.h>
#include <math.h>

#include "bobyqa.c"

static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 2);
    return (x[0] + 0.3) * (x[0] + 0.3) +
           2 * (x[1] - 0.4) * (x[1] - 0.4) + x[0] * x[1];
}

static double objective_three(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 3);
    return x[0]*x[0] + 2*x[1]*x[1] + 3*x[2]*x[2] +
           x[0]*x[1] + 0.5*x[0]*x[2] - x[1]*x[2];
}

static void check_three_dimensions(void)
{
    int n = 3, npt = 10, ndim = 13, kopt = 0, nevals = 0, force = 0;
    double x[] = {0, 0, 0}, lower[] = {-2, -2, -2}, upper[] = {2, 2, 2};
    double rho = 0.5, xbase[3], xpt[30], fval[10], gopt[3], hq[6], pq[10];
    double bmat[39], zmat[60], sl[] = {-2, -2, -2}, su[] = {2, 2, 2};
    const double expected_hessian[] = {2, 1, 4, 0.5, -1, 6};
    nlopt_stopping stop = {0};
    stop.n = 3; stop.minf_max = -HUGE_VAL; stop.nevals_p = &nevals;
    stop.maxeval = 20; stop.force_stop = &force;
    nlopt_result result = prelim_(&n, &npt, x, lower, upper, &rho, &stop,
                                  objective_three, NULL, xbase, xpt, fval,
                                  gopt, hq, pq, bmat, zmat, &ndim, sl, su, &kopt);
    assert(result == NLOPT_SUCCESS && nevals == 10 && kopt == 1);
    for (int i = 0; i < 6; ++i)
        assert(fabs(hq[i] - expected_hessian[i]) < 1e-12);
}

int main(void)
{
    const double interior_xpt[] = {0, -0.5, 0, 0.5, 0, -0.5,
                                   0, 0, 0.5, 0, -0.5, 0.5};
    const double interior_values[] = {0.41, 0.36, 0.11, 0.96, 1.71, -0.19};
    const double interior_hessian[] = {2, 1, 4};
    const double interior_bmat[] = {0, -1, 0, 1, 0, 0, 0, 0,
                                    0, 0, 1, 0, -1, 0, 0, 0};
    const double interior_zmat[] = {
        -5.6568542494923806, 2.8284271247461903, 0, 2.8284271247461903, 0, 0,
        -5.6568542494923806, 0, 2.8284271247461903, 0, 2.8284271247461903, 0,
        4, -4, -4, 0, 0, 4
    };
    const double boundary_xpt[] = {0, 0.5, 0, 1, 0, 0, 0, -0.5, 0, -1};
    const double boundary_values[] = {5.21, 6.76, 2.51, 8.81, 0.81};
    int n = 2, npt = 6, ndim = 8, kopt = 0, nevals = 0, force = 0;
    double x[] = {0, 0}, lower[] = {-2, -2}, upper[] = {2, 2}, rho = 0.5;
    double xbase[2], xpt[12], fval[6], gopt[2], hq[3], pq[6];
    double bmat[16], zmat[18], sl[] = {-2, -2}, su[] = {2, 2};
    nlopt_stopping stop = {0};
    stop.n = 2;
    stop.minf_max = -HUGE_VAL;
    stop.nevals_p = &nevals;
    stop.maxeval = 20;
    stop.force_stop = &force;
    nlopt_result result = prelim_(&n, &npt, x, lower, upper, &rho, &stop,
                                  objective, NULL, xbase, xpt, fval, gopt,
                                  hq, pq, bmat, zmat, &ndim, sl, su, &kopt);
    assert(result == NLOPT_SUCCESS && nevals == 6 && kopt == 6);
    for (int i = 0; i < 12; ++i) assert(fabs(xpt[i] - interior_xpt[i]) < 1e-12);
    for (int i = 0; i < 6; ++i) assert(fabs(fval[i] - interior_values[i]) < 1e-12);
    assert(fabs(gopt[0] - 0.6) < 1e-12 && fabs(gopt[1] + 1.6) < 1e-12);
    for (int i = 0; i < 3; ++i) assert(fabs(hq[i] - interior_hessian[i]) < 1e-12);
    for (int i = 0; i < 16; ++i) assert(fabs(bmat[i] - interior_bmat[i]) < 1e-12);
    for (int i = 0; i < 18; ++i) assert(fabs(zmat[i] - interior_zmat[i]) < 1e-12);
    npt = 5; ndim = 7; nevals = 0;
    x[0] = 0; x[1] = 2;
    lower[0] = 0;
    sl[0] = 0; sl[1] = -4;
    su[0] = 2; su[1] = 0;
    result = prelim_(&n, &npt, x, lower, upper, &rho, &stop,
                     objective, NULL, xbase, xpt, fval, gopt,
                     hq, pq, bmat, zmat, &ndim, sl, su, &kopt);
    assert(result == NLOPT_SUCCESS && nevals == 5 && kopt == 5);
    for (int i = 0; i < 10; ++i) assert(fabs(xpt[i] - boundary_xpt[i]) < 1e-12);
    for (int i = 0; i < 5; ++i) assert(fabs(fval[i] - boundary_values[i]) < 1e-12);
    assert(fabs(gopt[0] - 2.6) < 1e-12 && fabs(gopt[1] - 6.4) < 1e-12);
    assert(fabs(hq[0] - 2) < 1e-12 && fabs(hq[1]) < 1e-12 &&
           fabs(hq[2] - 4) < 1e-12);
    nevals = 0;
    x[0] = 0; x[1] = 2;
    stop.maxeval = 2;
    result = prelim_(&n, &npt, x, lower, upper, &rho, &stop,
                     objective, NULL, xbase, xpt, fval, gopt,
                     hq, pq, bmat, zmat, &ndim, sl, su, &kopt);
    assert(result == NLOPT_MAXEVAL_REACHED && nevals == 2 && kopt == 1);
    nevals = 0;
    x[0] = 0; x[1] = 2;
    stop.maxeval = 1;
    stop.minf_max = 6;
    result = prelim_(&n, &npt, x, lower, upper, &rho, &stop,
                     objective, NULL, xbase, xpt, fval, gopt,
                     hq, pq, bmat, zmat, &ndim, sl, su, &kopt);
    assert(result == NLOPT_STOPVAL_REACHED && nevals == 1 && kopt == 1);
    check_three_dimensions();
    return 0;
}
