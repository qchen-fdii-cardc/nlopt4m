#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int evaluations;

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && !gradient);
    ++evaluations;
    return (x[0] - 0.25) * (x[0] - 0.25) +
           3 * (x[1] + 0.5) * (x[1] + 0.5);
}

static double inequality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && !gradient);
    return 0.2 - x[0] - x[1];
}

static double equality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && !gradient);
    return x[0] - x[1] - 0.5;
}

static void check(int kind)
{
    nlopt_opt opt = nlopt_create(NLOPT_LN_COBYLA, 2);
    assert(opt);
    const double lower[] = {-1.0, -2.0}, upper[] = {2.0, 1.0};
    const double steps[] = {0.5, 0.25};
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_initial_step(opt, steps) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    if (kind == 3 || kind == 5) {
        assert(nlopt_add_inequality_constraint(opt, inequality, NULL, 1e-8) > 0);
        assert(nlopt_add_equality_constraint(opt, equality, NULL, 1e-8) > 0);
    }
    assert(nlopt_set_maxeval(opt, kind == 0 ? 1 : kind == 1 ? 2 : 500) > 0);
    if (kind == 2) assert(nlopt_set_xtol_abs1(opt, 1e-5) > 0);
    if (kind == 3) assert(nlopt_set_stopval(opt, 0.5) > 0);
    if (kind == 4) assert(nlopt_set_ftol_abs(opt, 1e-6) > 0);
    if (kind == 5) assert(nlopt_set_xtol_rel(opt, 1e-5) > 0);
    double x[] = {1, 0.5}, value = 0;
    evaluations = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    const int results[] = {5, 5, 4, 2, 3, 4};
    const int calls[] = {1, 2, 49, 6, 40, 27};
    const double points[][2] = {
        {1, 0.5}, {1, 0.5},
        {0.24999552082855891, -0.49999913125958906},
        {0.34999999999999998, -0.14999999999999983},
        {0.24997925557682554, -0.49996572316933635},
        {0.3500000127368102, -0.15000098312959342}
    };
    const double values[] = {
        3.5625, 3.5625, 2.2327106503444447e-11,
        0.37750000000000045, 3.9550344538742939e-09, 0.37749793797811565
    };
    assert(result == results[kind] && evaluations == calls[kind]);
    for (int j = 0; j < 2; ++j) assert(fabs(x[j] - points[kind][j]) < 1e-10);
    assert(fabs(value - values[kind]) < 1e-10);
    nlopt_destroy(opt);
}

int main(void)
{
    for (int kind = 0; kind < 6; ++kind) check(kind);
    return 0;
}
