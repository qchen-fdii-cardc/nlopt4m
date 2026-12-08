#include <assert.h>
#include <math.h>

static void newuoa_probe_initial(int n, int npt, int ndim, int best,
                                 const double *base, const double *points,
                                 const double *values, const double *gradient,
                                 const double *hessian, const double *implicit,
                                 const double *bmat, const double *zmat);
#include "newuoa-instrumented.c"

static int current_case;

static void check(double actual, double expected)
{
    assert(isfinite(actual) && fabs(actual - expected) < 1e-12);
}

static void newuoa_probe_initial(int n, int npt, int ndim, int best,
                                 const double *base, const double *points,
                                 const double *values, const double *gradient,
                                 const double *hessian, const double *implicit,
                                 const double *bmat, const double *zmat)
{
    const double bases[] = {0.1, -0.2, 0.3};
    const double pts[][10] = {
        {0, 0.5, 0, 0, -0.5, 0, 0, 0.5, 0, 0.5},
        {0, 0, 0.5, 0, 0, -0.5, 0, -0.5, -0.5, 0},
        {0, 0, 0, 0.5, 0, 0, -0.5, 0, -0.5, -0.5}
    };
    const double vals[][10] = {
        {0.142, 0.152, 1.062, 1.192, 0.632},
        {0.142, 0.152, 1.062, 1.192, 0.632, 0.222, 0.592},
        {0.142, 0.152, 1.062, 1.192, 0.632, 0.222, 0.592, 0.132, 0.672, 0.602},
        {0.142, 0.086, 0.39, 0.382, 0.278, 0.054, 0.142, -0.018, 0.054, 0.086}
    };
    const double gs[][3] = {
        {-0.48, 1.84, 2.1}, {-0.48, 0.84, 0.6},
        {-0.48, 0.84, 0.6}, {-0.192, 0.336, 0.24}
    };
    const double hs[][6] = {
        {2, 0, 0, 0, 0, 0}, {2, 0, 4, 0, 0, 6},
        {2, 0.4, 4, 0, 0, 6}, {0.32, 0.064, 0.64, 0, 0, 0.96}
    };
    const double zs[][10] = {
        {-5.6568542494923806, 2.8284271247461903, 0, 0, 2.8284271247461903, 0, 0, 0, 0, 0},
        {-5.6568542494923806, 0, 2.8284271247461903, 0, 0, 2.8284271247461903, 0, 0, 0, 0},
        {-5.6568542494923806, 0, 0, 2.8284271247461903, 0, 0, 2.8284271247461903, 0, 0, 0},
        {4, -4, 0, 0, 0, -4, 0, 4, 0, 0},
        {4, 0, 0, 0, 0, -4, -4, 0, 4, 0},
        {4, -4, 0, 0, 0, 0, -4, 0, 0, 4}
    };
    assert(n == 3 && best == (current_case >= 2 ? 7 : 0));
    for (int j = 0; j < n; ++j) {
        check(base[j], bases[j]);
        check(gradient[j], gs[current_case][j]);
        for (int i = 0; i < npt; ++i)
            check(points[j*npt+i], pts[j][i]);
        for (int i = 0; i < ndim; ++i) {
            double expected = 0;
            if (npt == 5 && j > 0) {
                if (i == 0) expected = -2;
                if (i == j+1) expected = 2;
                if (i == npt+j) expected = -0.125;
            } else {
                if (i == j+1) expected = 1;
                if (i == j+4) expected = -1;
            }
            check(bmat[j*ndim+i], expected);
        }
    }
    for (int i = 0; i < npt; ++i) {
        check(values[i], vals[current_case][i]);
        check(implicit[i], 0);
    }
    for (int i = 0; i < 6; ++i) check(hessian[i], hs[current_case][i]);
    for (int j = 0; j < npt-n-1; ++j)
        for (int i = 0; i < npt; ++i) check(zmat[j*npt+i], zs[j][i]);
}

static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 3);
    return (x[0]-0.3)*(x[0]-0.3) + 2*(x[1]+0.4)*(x[1]+0.4)
           + 3*(x[2]-0.2)*(x[2]-0.2) + 0.4*x[0]*x[1];
}

static void run(int npt, int bounded)
{
    int evaluations = 0, force = 0;
    double x[] = {0.1, -0.2, 0.3}, minf;
    double lower[] = {-0.1, -0.4, 0.1}, upper[] = {0.3, 0, 0.5};
    nlopt_stopping stop = {0};
    stop.n = 3; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = 20; stop.force_stop = &force;
    current_case = npt == 5 ? 0 : npt == 7 ? 1 : bounded ? 3 : 2;
    assert(newuoa(3, npt, x, bounded ? lower : NULL, bounded ? upper : NULL,
                  0.5, &stop, &minf, objective, NULL) == NLOPT_SUCCESS);
    assert(evaluations == npt);
}

int main(void)
{
    run(5, 0);
    run(7, 0);
    run(10, 0);
    run(10, 1);
    return 0;
}
