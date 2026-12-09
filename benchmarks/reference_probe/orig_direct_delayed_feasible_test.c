#include <assert.h>
#include <math.h>
#include <nlopt.h>

static double objective(unsigned n, const double *x, double *grad, void *data)
{
    (void)data;
    assert(n == 1 && !grad);
    return x[0] * x[0];
}

static double constraint(unsigned n, const double *x, double *grad, void *data)
{
    (void)data;
    assert(n == 1 && !grad);
    return 0.95 - x[0];
}

int main(void)
{
    for (int alg = 0; alg < 2; ++alg) {
        double x[] = {0.0}, lo[] = {-1.0}, hi[] = {1.0}, value;
        nlopt_opt opt = nlopt_create(alg ? NLOPT_GN_ORIG_DIRECT_L : NLOPT_GN_ORIG_DIRECT, 1);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, lo) > 0);
        assert(nlopt_set_upper_bounds(opt, hi) > 0);
        assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
        assert(nlopt_add_inequality_constraint(opt, constraint, NULL, 0) > 0);
        assert(nlopt_set_maxeval(opt, 1) > 0);
        assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
        assert(nlopt_get_numevals(opt) == 15);
        assert(fabs(x[0] - 0.9629629629629628) < 1e-12);
        assert(fabs(value - 0.92729766803840841) < 1e-12);
        nlopt_destroy(opt);
    }
}
