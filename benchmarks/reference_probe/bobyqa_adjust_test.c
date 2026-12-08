#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int calls;
static double first[2];

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && !gradient);
    if (calls++ == 0) { first[0] = x[0]; first[1] = x[1]; }
    return x[0] * x[0] + x[1] * x[1];
}

static void check(double x0, double x1, double upper0,
                  int expected_result, int expected_calls,
                  double first0, double first1)
{
    nlopt_opt opt = nlopt_create(NLOPT_LN_BOBYQA, 2);
    assert(opt);
    double lower[] = {0, 0}, upper[] = {upper0, 2}, step[] = {0.5, 0.5};
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_initial_step(opt, step) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    double x[] = {x0, x1}, value = 0;
    calls = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == expected_result && calls == expected_calls);
    if (calls) {
        assert(fabs(first[0] - first0) < 1e-12);
        assert(fabs(first[1] - first1) < 1e-12);
    }
    nlopt_destroy(opt);
}

int main(void)
{
    check(0.1, 1.9, 2, NLOPT_MAXEVAL_REACHED, 1, 0.5, 1.5);
    check(0, 2, 2, NLOPT_MAXEVAL_REACHED, 1, 0, 2);
    check(0.4, 1, 0.8, NLOPT_INVALID_ARGS, 0, 0, 0);
    return 0;
}
