#include <assert.h>
#include <math.h>

static void newuoa_probe_before(int n, int npt, int ndim, int idz, int knew,
                                double diff, double f, const double *center,
                                const double *xnew, const double *points,
                                const double *values, const double *gradient,
                                const double *hessian, const double *implicit,
                                const double *bmat, const double *zmat);
static void newuoa_probe_after(int n, int npt, const double *points,
                               const double *values, const double *gradient,
                               const double *hessian, const double *implicit);
static int newuoa_probe_mode;
static int before_called, after_called;
#include "newuoa-model-update-instrumented.c"

static void check(const double *actual, const double *expected, int n)
{
    for (int i = 0; i < n; ++i)
        assert(isfinite(actual[i]) && fabs(actual[i] - expected[i]) < 1e-12);
}

static void newuoa_probe_before(int n, int npt, int ndim, int idz, int knew,
                                double diff, double f, const double *center,
                                const double *xnew, const double *points,
                                const double *values, const double *gradient,
                                const double *hessian, const double *implicit,
                                const double *bmat, const double *zmat)
{
    const double centers[] = {0.23, -0.2075};
    const double xs[][2] = {{0.23, -0.2075}, {-0.3, 0.4}};
    const double pts[] = {0, 0.5, 0, -0.5, 0, 0, 0, 0.5, 0, -0.5};
    const double vals[] = {0.114, 0.134, 1.029, 0.594, 0.199};
    const double gs[] = {-0.46, 0.83};
    const double hs[] = {2, 0, 4};
    const double pqs[][5] = {{0, 0, 0, 0, 0}, {0, 0, 0.7, 0, 0}};
    const double bs[] = {0, 1, 0, -1, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0};
    const double zs[] = {11.036394982993304, -5.4061091049506258,
                         -0.36040727366337499, -0.32936741277370629,
                         -4.9405111916055962, 0, 2, -2, 2, -2};
    const double diffs[] = {-0.014317500000000011, 0.125};
    const double fs[] = {-0.03933, 1.25};
    int mode = newuoa_probe_mode;
    ++before_called;
    assert(n == 2 && npt == 5 && ndim == 7 && idz == mode + 1);
    assert(knew == (mode ? 2 : 0));
    assert(fabs(diff - diffs[mode]) < 1e-12 && fabs(f - fs[mode]) < 1e-12);
    check(center, centers, 2); check(xnew, xs[mode], 2);
    check(points, pts, 10); check(values, vals, 5); check(gradient, gs, 2);
    check(hessian, hs, 3); check(implicit, pqs[mode], 5);
    check(bmat, bs, 14); check(zmat, zs, 10);
}

static void newuoa_probe_after(int n, int npt, const double *points,
                               const double *values, const double *gradient,
                               const double *hessian, const double *implicit)
{
    const double pts[][10] = {
        {0.23, 0.5, 0, -0.5, 0, -0.2075, 0, 0.5, 0, -0.5},
        {0, 0.5, -0.3, -0.5, 0, 0, 0, 0.4, 0, -0.5}
    };
    const double vals[][5] = {
        {-0.03933, 0.134, 1.029, 0.594, 0.199},
        {0.114, 0.134, 1.25, 0.594, 0.199}
    };
    const double gs[][2] = {{-0.46, 0.83}, {-0.46, 0.955}};
    const double hs[][3] = {{2, 0, 4}, {2, 0, 4.175}};
    const double pqs[][5] = {
        {-1.7439003386040111, 0.85423868148805848, 0.056949245432537224,
         0.05204452573021344, 0.7806678859532018},
        {0.49719962836159581, -0.74355013045525065, 0.48376332463631688,
         -0.51483830140891662, 0.27742547886625457}
    };
    int mode = newuoa_probe_mode;
    ++after_called;
    assert(n == 2 && npt == 5);
    check(points, pts[mode], 10); check(values, vals[mode], 5);
    check(gradient, gs[mode], 2); check(hessian, hs[mode], 3);
    check(implicit, pqs[mode], 5);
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
    assert(evaluations == 6);
}

int main(void)
{
    run(0);
    run(1);
    assert(before_called == 2 && after_called == 2);
    return 0;
}
