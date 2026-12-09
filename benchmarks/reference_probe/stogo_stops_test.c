#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct calls { int n; int gradients; };

static double objective(unsigned n, const double *x, double *g, void *data)
{
    struct calls *calls = data;
    assert(n == 2);
    ++calls->n;
    if (g) {
        ++calls->gradients;
        g[0] = 2 * (x[0] - 0.2);
        g[1] = 2 * (x[1] - 0.7);
    }
    return (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7);
}

int main(void)
{
    for (int alg = 0; alg < 2; ++alg)
        for (int kind = 0; kind < 4; ++kind) {
            double x[] = {0.8, 1.8}, lower[] = {-1, 0}, upper[] = {1, 2}, value;
            if (kind >= 2) x[1] = lower[1] = upper[1] = 0.25;
            if (kind == 3) x[0] = lower[0] = upper[0] = 0.8;
            struct calls calls = {0};
            nlopt_srand(42);
            nlopt_opt opt = nlopt_create(alg ? NLOPT_GD_STOGO_RAND : NLOPT_GD_STOGO, 2);
            assert(opt);
            assert(nlopt_set_lower_bounds(opt, lower) > 0);
            assert(nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_min_objective(opt, objective, &calls) > 0);
            assert(nlopt_set_maxeval(opt, 20) > 0);
            if (kind == 0) assert(nlopt_set_stopval(opt, 1.0) > 0);
            if (kind == 1) assert(nlopt_set_stopval(opt, 0.0) > 0);
            assert(nlopt_optimize(opt, x, &value) == NLOPT_SUCCESS);
            int expected = kind == 0 ? 3 : kind == 3 ? 0 : 20;
            assert(nlopt_get_numevals(opt) == expected);
            assert(calls.n == (kind == 3 ? 1 : expected));
            assert(calls.gradients == expected);
            assert(fabs(x[0] - (kind == 3 ? 0.8 : 0.2)) < 1e-12);
            assert(fabs(x[1] - (kind >= 2 ? 0.25 : 0.7)) < 1e-12);
            assert(fabs(value - (kind == 3 ? 0.5625 : kind == 2 ? 0.2025 : 0)) < 1e-12);
            nlopt_destroy(opt);
        }
}
