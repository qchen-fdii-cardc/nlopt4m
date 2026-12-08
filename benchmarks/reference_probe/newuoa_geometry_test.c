#include <assert.h>
#include <math.h>
#include "newuoa.c"

static void run(int idz, int knew, double radius, const double *expected)
{
    int n = 2, npt = 5, ndim = 7;
    double points[] = {0, 0.4, -0.3, 0.7, -0.2,
                       0.2, 0.5, 0, -0.1, 0.8};
    double center[] = {0.25, -0.5};
    double bmat[] = {0.2, -0.1, 0.3, 0.5, 0.7, 0.4, -0.2,
                     -0.4, 0.9, 0.8, -0.6, 0.1, -0.2, 0.6};
    double zmat[] = {0.5, -0.7, 0.3, 0.1, 0.9,
                     0.4, 0.6, -0.8, 0.2, -0.5};
    double d[2], alpha, hcol[5], gc[2], gd[2], s[2], w[2];
    nlopt_result ret = biglag_(&n, &npt, center, points, bmat, zmat, &idz,
                               &ndim, &knew, &radius, d, &alpha, hcol, gc,
                               gd, s, w, NULL, NULL, NULL);
    assert(ret == NLOPT_SUCCESS);
    for (int i = 0; i < 2; ++i)
        assert(isfinite(d[i]) && fabs(d[i] - expected[i]) < 1e-12);
    assert(isfinite(alpha) && fabs(alpha - expected[2]) < 1e-12);
}

int main(void)
{
    const double expected[][3] = {
        {-0.39922978960887351, -0.44790130061080929, 0.73000000000000009},
        {-0.24706726154204259, -0.5467703066865609, 0.55000000000000016},
        {-0.03170490630638071, -0.59916174687316592, -0.73000000000000009},
        {0.44513299994855293, -0.8954644673892993, 0.41000000000000003}
    };
    run(1, 3, 0.6, expected[0]);
    run(2, 3, 0.6, expected[1]);
    run(3, 3, 0.6, expected[2]);
    run(1, 1, 1.0, expected[3]);
    return 0;
}
