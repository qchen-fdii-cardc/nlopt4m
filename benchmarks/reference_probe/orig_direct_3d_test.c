#include <assert.h>
#include <math.h>
#include <nlopt.h>

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 3 && !gradient);
    ++*calls;
    return (x[0] - 0.2) * (x[0] - 0.2) +
           (x[1] - 0.7) * (x[1] - 0.7) +
           (x[2] + 0.3) * (x[2] + 0.3);
}

int main(void)
{
    for (int local = 0; local < 2; ++local) {
        int calls = 0;
        double x[] = {0.8, 1.8, 0.0}, value;
        double lower[] = {-1, 0, -2}, upper[] = {1, 2, 2};
        nlopt_opt opt = nlopt_create(local ? NLOPT_GN_ORIG_DIRECT_L : NLOPT_GN_ORIG_DIRECT, 3);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, objective, &calls) > 0);
        assert(nlopt_set_maxeval(opt, 100) > 0);
        assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
        assert(calls == 113 && nlopt_get_numevals(opt) == calls);
        assert(fabs(x[0] - 0.19753086419753085) < 1e-12);
        assert(fabs(x[1] - (local ? 0.70096021947873799 : 0.70370370370370372)) < 1e-12);
        assert(fabs(x[2] + 0.29629629629629628) < 1e-12);
        assert(fabs(value - (local ? 2.0736074183211524e-05 : 3.3531473860692568e-05)) < 1e-12);
        nlopt_destroy(opt);
    }
}
