#include <assert.h>
#include <math.h>

static void newuoa_probe_shift_before(int n, int npt, int ndim, int idz,
                                     const double *base, const double *center,
                                     const double *points, const double *gradient,
                                     const double *hessian, const double *pq,
                                     const double *bmat, const double *zmat);
static void newuoa_probe_shift_after(int n, int npt, int ndim, const double *base,
                                    const double *center, const double *points,
                                    const double *gradient, const double *hessian,
                                    const double *bmat);
static int newuoa_probe_mode;
static int before_called, after_called;
#include "newuoa-shift-instrumented.c"

static void check(const double *actual, const double *expected, int n)
{
    for (int i = 0; i < n; ++i)
        assert(isfinite(actual[i]) && fabs(actual[i] - expected[i]) < 1e-12);
}

static void newuoa_probe_shift_before(int n, int npt, int ndim, int idz,
                                     const double *base, const double *center,
                                     const double *points, const double *gradient,
                                     const double *hessian, const double *pq,
                                     const double *bmat, const double *zmat)
{
    const double bases[] = {0.1, -0.2}, centers[] = {0.3, -0.2};
    const double pts[] = {0, 0.5, 0, -0.5, 0, 0, 0, 0.5, 0, -0.5};
    const double gs[] = {-0.46, 0.83}, hs[] = {2, 0, 4};
    const double pqs[] = {0.2, 0, -0.3, 0, 0};
    const double bs[] = {0, 1, 0, -1, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0};
    const double zs[] = {-5.6568542494923806, 2.8284271247461903, 0, 2.8284271247461903, 0,
                         -5.6568542494923806, 0, 2.8284271247461903, 0, 2.8284271247461903};
    ++before_called;
    assert(n == 2 && npt == 5 && ndim == 7 && idz == newuoa_probe_mode);
    check(base, bases, 2); check(center, centers, 2); check(points, pts, 10);
    check(gradient, gs, 2); check(hessian, hs, 3); check(pq, pqs, 5);
    check(bmat, bs, 14); check(zmat, zs, 10);
}

static void newuoa_probe_shift_after(int n, int npt, int ndim, const double *base,
                                    const double *center, const double *points,
                                    const double *gradient, const double *hessian,
                                    const double *bmat)
{
    const double bases[] = {0.4, -0.4}, centers[] = {0, 0};
    const double pts[] = {-0.3, 0.2, -0.3, -0.8, -0.3, 0.2, 0.2, 0.7, 0.2, -0.3};
    const double gs[] = {0.14, 0.045}, hs[] = {2.009, -0.051, 4.064};
    const double bs[][14] = {
        {-2.4, 2.2, 0, 0.2, 0, -0.04, 0.06, 1.6, 0, 0.2, 0, -1.8, 0.06, -0.09},
        {2.4, -0.2, 0, -2.2, 0, -0.4, 0.06, 1.6, 0, 0.2, 0, -1.8, 0.06, -0.09}
    };
    ++after_called;
    assert(n == 2 && npt == 5 && ndim == 7);
    check(base, bases, 2); check(center, centers, 2); check(points, pts, 10);
    check(gradient, gs, 2); check(hessian, hs, 3);
    check(bmat, bs[newuoa_probe_mode - 1], 14);
}

static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 2);
    return (x[0]-0.3)*(x[0]-0.3) + 2*(x[1]+0.4)*(x[1]+0.4)
           + 0.3*x[0]*x[1];
}

static void run(int mode)
{
    int evaluations = 0, force = 0;
    double x[] = {0.1, -0.2}, minf;
    nlopt_stopping stop = {0};
    stop.n = 2; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = 20; stop.force_stop = &force;
    newuoa_probe_mode = mode;
    assert(newuoa(2, 5, x, NULL, NULL, 0.5, &stop, &minf, objective, NULL) == NLOPT_SUCCESS);
    assert(evaluations == 5);
}

int main(void)
{
    run(1); run(2);
    assert(before_called == 2 && after_called == 2);
    return 0;
}
