#include <assert.h>
#include <math.h>
#include <nlopt.h>

static double trace[2];
static int calls;

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 1 && gradient && calls < 2);
    trace[calls++] = x[0];
    gradient[0] = 2 * x[0];
    return x[0] * x[0];
}

static double constraint(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 1 && gradient);
    gradient[0] = -1;
    return 1 - x[0];
}

int main(void)
{
    nlopt_opt opt = nlopt_create(NLOPT_LD_MMA, 1);
    assert(opt);
    assert(nlopt_set_lower_bounds1(opt, -2) > 0);
    assert(nlopt_set_upper_bounds1(opt, 2) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    assert(nlopt_add_inequality_constraint(opt, constraint, NULL, 0) > 0);
    assert(nlopt_set_maxeval(opt, 2) > 0);
    double x[] = {0}, value = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == NLOPT_MAXEVAL_REACHED && calls == 2);
    assert(trace[0] == 0 && fabs(trace[1] - 1) < 1e-12);
    assert(fabs(x[0] - 1) < 1e-12 && fabs(value - 1) < 1e-12);
    nlopt_destroy(opt);
    return 0;
}
