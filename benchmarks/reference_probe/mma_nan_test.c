#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int calls;
static double trace[200];

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 1 && gradient && calls < 200);
    trace[calls++] = x[0];
    gradient[0] = 2 * (x[0] - 0.1);
    return (x[0] - 0.1) * (x[0] - 0.1);
}

static double nonlinear(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 1 && gradient);
    gradient[0] = -2 * x[0];
    return 1 - x[0] * x[0];
}

static double inactive(unsigned n, const double *x, double *gradient, void *data)
{
    (void)x;
    (void)data;
    assert(n == 1 && gradient);
    gradient[0] = NAN;
    return NAN;
}

int main(void)
{
    static const double expected[] = {
        1.5, 1.2133935145027985, 1.0508651673076734,
        1.0032059001282494, 1.0000122209926221, 0.999999995747756
    };
    nlopt_opt opt = nlopt_create(NLOPT_LD_MMA, 1);
    assert(opt);
    assert(nlopt_set_lower_bounds1(opt, 0) > 0);
    assert(nlopt_set_upper_bounds1(opt, 2) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    assert(nlopt_add_inequality_constraint(opt, nonlinear, NULL, 1e-6) > 0);
    assert(nlopt_add_inequality_constraint(opt, inactive, NULL, 1e-6) > 0);
    assert(nlopt_set_maxeval(opt, 20) > 0);
    double x[] = {1.5}, value = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == NLOPT_MAXEVAL_REACHED && calls == 20);
    assert(fabs(x[0] - 0.999999995747756) < 1e-10);
    assert(fabs(value - 0.80999999234596087) < 1e-10);
    for (int i = 0; i < 6; ++i)
        assert(fabs(trace[i] - expected[i]) < 1e-10);
    nlopt_destroy(opt);
    return 0;
}
