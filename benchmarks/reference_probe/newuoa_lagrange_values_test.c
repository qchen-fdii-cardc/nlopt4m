#include <assert.h>
#include <math.h>

static void newuoa_probe_lagrange(int n, int npt, int ndim, int idz, int best,
                                  const double *points, const double *center,
                                  const double *bmat, const double *zmat,
                                  const double *step, const double *w,
                                  const double *vlag, double beta);
static int newuoa_probe_mode;
#include "newuoa-lagrange-instrumented.c"

static void newuoa_probe_lagrange(int n, int npt, int ndim, int idz, int best,
                                  const double *points, const double *center,
                                  const double *bmat, const double *zmat,
                                  const double *step, const double *w,
                                  const double *vlag, double beta)
{
    const double pts[] = {0, 0.5, 0, -0.5, 0, 0, 0, 0.5, 0, -0.5};
    const double zs[] = {-5.6568542494923806, 2.8284271247461903, 0, 2.8284271247461903, 0,
                         -5.6568542494923806, 0, 2.8284271247461903, 0, 2.8284271247461903};
    const double ws[][5] = {{0, 0.005, 0.005, 0.005, 0.005},
                            {0, 0.00375, -0.0025, 0.00375, -0.0025}};
    const double vs[][7] = {{0.68, 0.28, -0.12, -0.12, 0.28, 0, 0},
                            {0.2, 1.04, 0.16, -0.16, -0.24, 0, 0.1}};
    const double bs[][14] = {{0, 1, 0, -1, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0},
                             {0, 1, 0, -1, 0, 0.4, -0.2, 0, 0, 1, 0, -1, -0.2, 0.6}};
    const double cs[][2] = {{0, 0}, {0.1, -0.15}};
    const double ds[][2] = {{0.2, -0.2}, {0.1, 0.2}};
    const double betas[] = {0.0016, -0.018475, 0.04275};
    int mode = newuoa_probe_mode;
    int data = mode != 0;
    assert(n == 2 && npt == 5 && ndim == 7 && idz == data + 1 && best == data);
    assert(fabs(beta - betas[mode]) < 1e-12);
    for (int i = 0; i < 10; ++i) {
        assert(fabs(points[i] - pts[i]) < 1e-12);
        assert(fabs(zmat[i] - zs[i]) < 1e-12);
    }
    for (int i = 0; i < 14; ++i) assert(fabs(bmat[i] - bs[data][i]) < 1e-12);
    for (int i = 0; i < 2; ++i) {
        assert(fabs(center[i] - cs[data][i]) < 1e-12);
        assert(fabs(step[i] - ds[data][i]) < 1e-12);
    }
    for (int i = 0; i < npt; ++i) assert(fabs(w[i] - ws[data][i]) < 1e-12);
    for (int i = 0; i < ndim; ++i) assert(fabs(vlag[i] - vs[data][i]) < 1e-12);
}

static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 2);
    return (x[0]-0.3)*(x[0]-0.3) + 2*(x[1]+0.4)*(x[1]+0.4);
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
    run(0);
    run(1);
    run(2);
    return 0;
}
