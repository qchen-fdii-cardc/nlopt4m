#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int calls;
static double trace[200][2];

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient && calls < 200);
    trace[calls][0] = x[0];
    trace[calls++][1] = x[1];
    gradient[0] = 2 * (x[0] - 0.1);
    gradient[1] = 2 * (x[1] - 0.2);
    return (x[0] - 0.1) * (x[0] - 0.1) +
           (x[1] - 0.2) * (x[1] - 0.2);
}

static double constraint1(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient);
    gradient[0] = -1;
    gradient[1] = -1;
    return 1 - x[0] - x[1];
}

static double constraint2(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient);
    gradient[0] = 1;
    gradient[1] = 0;
    return x[0] - 0.8;
}

static void check(int kind)
{
    static const int expected_result[] = {5, 3, 4, 5};
    static const int expected_calls[] = {12, 22, 22, 200};
    static const double expected_trace[][2] = {
        {0, 0},
        {0.48229238952752806, 0.91831983143847451},
        {0.96458477905505613, 1.836639662876949},
        {1.0893382862227472, 2},
        {1.2309392736097799, 2},
        {1.2309392736097799, 2},
        {1.2309392736097799, 2},
        {1.3827551893697367, 2},
        {1.3827551893697367, 2},
        {1.3827551893697367, 2}
    };
    nlopt_opt opt = nlopt_create(NLOPT_LD_MMA, 2);
    assert(opt);
    double lower[] = {-2, -2}, upper[] = {2, 2};
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    assert(nlopt_add_inequality_constraint(opt, constraint1, NULL, 1e-8) > 0);
    assert(nlopt_add_inequality_constraint(opt, constraint2, NULL, 1e-8) > 0);
    assert(nlopt_set_maxeval(opt, kind == 0 ? 12 : 200) > 0);
    if (kind == 1) assert(nlopt_set_ftol_rel(opt, 1e-8) > 0);
    if (kind == 2) assert(nlopt_set_xtol_abs1(opt, 1e-6) > 0);
    if (kind == 3) assert(nlopt_set_stopval(opt, 0.246) > 0);
    double x[] = {0, 0}, value = 0;
    calls = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == expected_result[kind] && calls == expected_calls[kind]);
    for (int j = 0; j < 2; ++j)
        assert(fabs(x[j] - expected_trace[1][j]) < 1e-12);
    assert(fabs(value - 0.66213085132846561) < 1e-12);
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace[i][j] - expected_trace[i][j]) < 1e-12);
    nlopt_destroy(opt);
}

int main(void)
{
    for (int i = 0; i < 4; ++i) check(i);
    return 0;
}
