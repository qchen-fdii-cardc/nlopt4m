#include <assert.h>
#include <math.h>
#include <nlopt.h>

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 2 && !gradient);
    ++*(int *)data;
    return (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7);
}

int main(void)
{
    for (int local = 0; local < 2; ++local) {
        for (int scenario = 0; scenario < 6; ++scenario) {
            double x[] = {0.8, 1.8}, value;
            double lower[] = {-1, 0}, upper[] = {1, 2};
            int calls = 0;
            nlopt_opt opt = nlopt_create(local ? NLOPT_GN_ORIG_DIRECT_L : NLOPT_GN_ORIG_DIRECT, 2);
            assert(opt);
            assert(nlopt_set_lower_bounds(opt, lower) > 0);
            assert(nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_min_objective(opt, objective, &calls) > 0);
            assert(nlopt_set_maxeval(opt, scenario == 0 || scenario == 5 ? 1 : 100) > 0);
            if (scenario <= 1 || scenario == 4) assert(nlopt_set_stopval(opt, scenario == 1 ? 0.0460493827160494 : 1.0) > 0);
            if (scenario == 2 || scenario >= 4) assert(nlopt_set_xtol_rel(opt, 0.2) > 0);
            if (scenario == 3) assert(nlopt_set_param(opt, "sigma_reltol", 0.001) > 0);
            int status = nlopt_optimize(opt, x, &value);
            assert(status == (scenario <= 1 ? NLOPT_STOPVAL_REACHED : NLOPT_XTOL_REACHED));
            assert(calls == (scenario == 3 ? (local ? 27 : 19) : 11));
            if (scenario != 3) {
                assert(x[0] == 0 && fabs(x[1] - 7.0/9.0) < 1e-12);
            }
            nlopt_destroy(opt);
        }
    }
}
