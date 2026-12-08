#include <assert.h>
#include <math.h>

static int mode, called;
static void newuoa_probe_setup(int n, int npt, int ndim, int *idz, int *kopt,
                               int *ksave, double *delta, double *rho,
                               double *ratio, int *itest, double *gqsq,
                               double *fval, double *gq, double *hq,
                               double *pq, double *bmat, double *zmat);
static void newuoa_probe_result(int n, int npt, int itest, const double *gq,
                                const double *hq, const double *pq);
#include "newuoa-least-norm-instrumented.c"

static void newuoa_probe_setup(int n, int npt, int ndim, int *idz, int *kopt,
                               int *ksave, double *delta, double *rho,
                               double *ratio, int *itest, double *gqsq,
                               double *fval, double *gq, double *hq,
                               double *pq, double *bmat, double *zmat)
{
    assert(n == 2 && npt == 5 && ndim == 7);
    *idz = mode + 1; *kopt = 1; *ksave = 0;
    *delta = 1; *rho = 1; *ratio = 0; *itest = 2; *gqsq = 500;
    for (int k = 0; k < npt; ++k) {
        fval[k] = k + 1; pq[k] = k + 1;
    }
    gq[0] = 20; gq[1] = 10;
    for (int i = 0; i < 3; ++i) hq[i] = i + 2;
    for (int i = 0; i < 2 * ndim; ++i) bmat[i] = 0;
    bmat[0] = 1; bmat[ndim + 1] = 1;
    for (int i = 0; i < 2 * npt; ++i) zmat[i] = 0;
    zmat[0] = 1; zmat[2] = 1; zmat[npt + 1] = 1; zmat[npt + 3] = 1;
}

static void newuoa_probe_result(int n, int npt, int itest, const double *gq,
                                const double *hq, const double *pq)
{
    const double expected[] = {mode ? -2 : 2, 4, mode ? -2 : 2, 4, 0};
    assert(n == 2 && npt == 5 && itest == 0);
    assert(gq[0] == 0 && gq[1] == 1);
    for (int i = 0; i < 3; ++i) assert(hq[i] == 0);
    for (int i = 0; i < npt; ++i) assert(pq[i] == expected[i]);
    ++called;
}

static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 2);
    return (x[0]-0.3)*(x[0]-0.3) + 2*(x[1]+0.4)*(x[1]+0.4)
           + 0.3*x[0]*x[1];
}

int main(void)
{
    for (mode = 0; mode < 2; ++mode) {
        int evaluations = 0, force = 0;
        double x[] = {0.1, -0.2}, minf;
        nlopt_stopping stop = {0};
        stop.n = 2; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
        stop.maxeval = 20; stop.force_stop = &force;
        assert(newuoa(2, 5, x, NULL, NULL, 0.5, &stop, &minf,
                      objective, NULL) == NLOPT_SUCCESS);
        assert(evaluations == 6);
    }
    assert(called == 2);
    return 0;
}
