#include <assert.h>
#include <math.h>
#include "newuoa.c"

static void check(const double *values, const double *expected, int n)
{
    for (int i = 0; i < n; ++i)
        assert(isfinite(values[i]) && fabs(values[i] - expected[i]) < 1e-12);
}

int main(void)
{
    const double quadratic_gradient[] = {-0.8554, 1.00955, -2.26615};
    const double lagrange_gradient[] = {1.035, -2.02875, 0.52835};
    const double flipped_gradient[] = {-1.035, 2.02875, -0.52835};
    const double sphere_gradient[] = {-0.2, 0.4, -0.5};
    const unsigned n = 3;
    double points[] = {0, 0.4, -0.3, 0.7,
                       0.2, 0.5, 0, -0.1,
                       -0.4, 0.1, 0.3, 0.6};
    double center[] = {0.25, -0.5, 0.75}, step[] = {-0.1, 0.2, -0.25};
    double gq[] = {-1, 2, -3}, hq[] = {2, 0.5, 4, -0.2, 0.3, 1.5};
    double pq[] = {0.2, -0.4, 0.1, 0.3}, product[3], gradient[3];
    quad_model_data model = {4, points, pq, hq, gq, center, product, 0};
    double value = quad_model(n, step, gradient, &model);
    assert(fabs(value + 1.907125) < 1e-12);
    check(gradient, quadratic_gradient, 3);
    double hcol[] = {0.2, 0.7, -0.5, 0.1};
    double bmat[] = {1,0,0,0,0,0,0, -2,0,0,0,0,0,0, 0.5,0,0,0,0,0,0};
    lag_data lag_model = {4, 7, 0, hcol, points, bmat, center, 0};
    value = lag(n, step, gradient, &lag_model);
    assert(fabs(value - 1.014025) < 1e-12);
    check(gradient, lagrange_gradient, 3);
    lag_model.flipsign = 1;
    value = lag(n, step, gradient, &lag_model);
    assert(fabs(value + 1.014025) < 1e-12);
    check(gradient, flipped_gradient, 3);
    double radius = 0.6;
    value = rho_constraint(n, step, gradient, &radius);
    assert(fabs(value + 0.2475) < 1e-12);
    check(gradient, sphere_gradient, 3);
    return 0;
}
