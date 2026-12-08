#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "bobyqa.c"

static double objective_three(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 3);
    return x[0]*x[0] + 2*x[1]*x[1] + 3*x[2]*x[2] +
           x[0]*x[1] + 0.5*x[0]*x[2] - x[1]*x[2];
}

static void check_three_dimensions(void)
{
    const double expected[3][8] = {
        {0.5, 0, 0, 0.5, 0, 0, 40, 1},
        {-1.2, 0, 0, -1.2, 0, 0, 8.0000000000000018, 16.6464},
        {-0.35355339059327373, 0, -0.35355339059327373, 0, 0, 0, 16, 0},
    };
    int n = 3, npt = 10, ndim = 13, kopt = 0, nevals = 0, force = 0;
    double x[] = {0, 0, 0}, lower[] = {-2, -2, -2}, upper[] = {2, 2, 2};
    double rho = 0.5, xbase[3], xpt[30], fval[10], gopt[3], hq[6], pq[10];
    double bmat[39], zmat[60], sl[] = {-2, -2, -2}, su[] = {2, 2, 2};
    nlopt_stopping stop = {0};
    stop.n = n; stop.minf_max = -HUGE_VAL; stop.nevals_p = &nevals;
    stop.maxeval = 20; stop.force_stop = &force;
    nlopt_result result = prelim_(&n, &npt, x, lower, upper, &rho, &stop,
                                  objective_three, NULL, xbase, xpt, fval,
                                  gopt, hq, pq, bmat, zmat, &ndim, sl, su, &kopt);
    assert(result == NLOPT_SUCCESS && kopt == 1);
    double xopt[] = {0, 0, 0};
    for (int kind = 0; kind < 3; ++kind) {
        int knew = kind == 0 ? 2 : kind == 1 ? 5 : 10;
        double radius = kind == 1 ? 1.2 : 0.5;
        double xnew[3], xalt[3] = {0, 0, 0}, alpha, cauchy;
        double glag[3], hcol[10], w[6];
        altmov_(&n, &npt, xpt, xopt, bmat, zmat, &ndim, sl, su, &kopt, &knew,
                &radius, xnew, xalt, &alpha, &cauchy, glag, hcol, w);
        const double actual[] = {
            xnew[0], xnew[1], xnew[2], xalt[0], xalt[1], xalt[2], alpha, cauchy
        };
        for (int i = 0; i < 8; ++i) {
            if (i >= 3 && i <= 5 && cauchy == 0) continue;
            if (!isfinite(actual[i]) || fabs(actual[i] - expected[kind][i]) > 1e-12) {
                fprintf(stderr, "3D case %d output %d: %.17g != %.17g\n",
                        kind, i, actual[i], expected[kind][i]);
                assert(0);
            }
        }
    }
}

int main(void)
{
    const double expected[10][6] = {
        {-1.5733126291998989, 1.0366563145999494, -1.3485281374238571, 1.3485281374238571, 80.000000000000014, 39.364488286245681},
        {-0.72360679774997894, 0.94721359549995787, -0.72360679774997894, 0.052786404500042072, 24, 2.6180339887498949},
        {-1.5733126291998989, 1.0366563145999494, 0.57331262919989912, 1.0366563145999494, 24, 30.950101860478561},
        {-0.94721359549995787, 0.72360679774997894, -1, 0.5, 8.0000000000000018, 1.0000000000000009},
        {-0.5, 1.7, -0.5, 1.7, 8.0000000000000018, 16.646400000000007},
        {-0.052786404500042072, 0.27639320225002106, 0, 0, 80.000000000000014, 0},
        {-0.5, -0.69999999999999996, -0.5, -0.69999999999999996, 24, 5.7599999999999998},
        {0, 0.5, 0, 0.5, 24, 1},
        {0.69999999999999996, 0.5, 0.69999999999999996, 0.5, 8.0000000000000018, 0},
        {-0.052786404500042072, 0.27639320225002106, -0.5, 0.24999999999999994, 8.0000000000000018, 0},
    };
    int n = 2, npt = 6, ndim = 8, kopt = 6;
    double xpt[] = {0, -0.5, 0, 0.5, 0, -0.5,
                    0, 0, 0.5, 0, -0.5, 0.5};
    double xopt[] = {-0.5, 0.5};
    double bmat[] = {0, -1, 0, 1, 0, 0, 0, 0,
                     0, 0, 1, 0, -1, 0, 0, 0};
    double zmat[] = {-5.6568542494923806, 2.8284271247461903, 0, 2.8284271247461903, 0, 0,
                     -5.6568542494923806, 0, 2.8284271247461903, 0, 2.8284271247461903, 0,
                     4, -4, -4, 0, 0, 4};
    for (int kind = 0; kind < 10; ++kind) {
        int knew = kind % 5 + 1;
        double lower[] = {-2, -2}, upper[] = {2, 2};
        if (kind >= 5) { lower[0] = -0.5; upper[1] = 0.5; }
        double radius = kind % 2 ? 0.5 : 1.2;
        double xnew[2], xalt[2] = {0, 0}, alpha, cauchy;
        double glag[2], hcol[6], w[4];
        altmov_(&n, &npt, xpt, xopt, bmat, zmat, &ndim, lower, upper,
                &kopt, &knew, &radius, xnew, xalt, &alpha, &cauchy,
                glag, hcol, w);
        const double actual[] = {xnew[0], xnew[1], xalt[0], xalt[1], alpha, cauchy};
        for (int i = 0; i < 6; ++i) {
            if ((i == 2 || i == 3) && cauchy == 0) continue;
            if (!isfinite(actual[i]) || fabs(actual[i] - expected[kind][i]) > 1e-12) {
                fprintf(stderr, "case %d output %d: %.17g != %.17g\n",
                        kind, i, actual[i], expected[kind][i]);
                assert(0);
            }
        }
    }
    check_three_dimensions();
    return 0;
}
