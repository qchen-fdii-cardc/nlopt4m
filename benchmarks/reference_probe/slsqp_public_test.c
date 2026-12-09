#include <assert.h>
#include <math.h>
#include <nlopt.h>

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 1);
    ++*calls;
    if (gradient) gradient[0] = 2 * x[0];
    return x[0] * x[0];
}

static double inequality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 1);
    if (gradient) gradient[0] = -1;
    return 1 - x[0];
}

static double objective2(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2);
    ++*calls;
    if (gradient) { gradient[0] = 2 * x[0]; gradient[1] = 2 * x[1]; }
    return x[0] * x[0] + x[1] * x[1];
}

static double equality2(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2);
    if (gradient) { gradient[0] = 0; gradient[1] = 1; }
    return x[1] - 0.25;
}

static double inequality2(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2);
    if (gradient) { gradient[0] = -1; gradient[1] = 0; }
    return 1 - x[0];
}

int main(void)
{
    for (int budget = 1; budget <= 5; ++budget) {
        const int expected_calls[] = {1, 2, 3, 4, 4};
        const double expected_x[] = {2, 2, 0, 0, 0};
        int calls = 0;
        double x[] = {2}, value;
        nlopt_opt opt = nlopt_create(NLOPT_LD_SLSQP, 1);
        assert(opt);
        assert(nlopt_set_min_objective(opt, objective, &calls) > 0);
        assert(nlopt_set_maxeval(opt, budget) > 0);
        nlopt_result result = nlopt_optimize(opt, x, &value);
        assert(result == (budget < 5 ? NLOPT_MAXEVAL_REACHED : NLOPT_ROUNDOFF_LIMITED));
        assert(calls == expected_calls[budget - 1] && fabs(x[0] - expected_x[budget - 1]) < 1e-12);
        assert(fabs(value - x[0] * x[0]) < 1e-12);
        nlopt_destroy(opt);
    }
    for (int budget = 1; budget <= 6; ++budget) {
        const double expected_x[] = {0, 1, 0.5, 0.5, 1, 1};
        int calls = 0;
        double x[] = {0}, value, lower[] = {-2}, upper[] = {2};
        nlopt_opt opt = nlopt_create(NLOPT_LD_SLSQP, 1);
        assert(opt);
        assert(nlopt_set_min_objective(opt, objective, &calls) > 0);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_add_inequality_constraint(opt, inequality, NULL, 0) > 0);
        assert(nlopt_set_maxeval(opt, budget) > 0);
        nlopt_result result = nlopt_optimize(opt, x, &value);
        assert(result == NLOPT_MAXEVAL_REACHED && calls == budget);
        assert(fabs(x[0] - expected_x[budget - 1]) < 1e-12);
        assert(fabs(value - x[0] * x[0]) < 1e-12);
        nlopt_destroy(opt);
    }
    for (int kind = 0; kind < 5; ++kind) {
        const nlopt_result expected[] = {NLOPT_STOPVAL_REACHED, NLOPT_STOPVAL_REACHED,
                                         NLOPT_ROUNDOFF_LIMITED, NLOPT_FTOL_REACHED,
                                         NLOPT_XTOL_REACHED};
        const int expected_calls[] = {3, 1, 4, 4, 4};
        int calls = 0;
        double x[] = {2}, value;
        nlopt_opt opt = nlopt_create(NLOPT_LD_SLSQP, 1);
        assert(opt);
        assert(nlopt_set_min_objective(opt, objective, &calls) > 0);
        assert(nlopt_set_maxeval(opt, 20) > 0);
        if (kind == 0) assert(nlopt_set_stopval(opt, 4) > 0);
        if (kind == 1) assert(nlopt_set_stopval(opt, 4.0001) > 0);
        if (kind == 2) assert(nlopt_set_stopval(opt, 0) > 0);
        if (kind == 3) assert(nlopt_set_ftol_abs(opt, 1e-8) > 0);
        if (kind == 4) assert(nlopt_set_xtol_abs1(opt, 1e-8) > 0);
        nlopt_result result = nlopt_optimize(opt, x, &value);
        assert(result == expected[kind] && calls == expected_calls[kind]);
        assert(fabs(value - x[0] * x[0]) < 1e-12);
        nlopt_destroy(opt);
    }
    for (int budget = 1; budget <= 8; ++budget) {
        int calls = 0;
        double x[] = {0, 0}, value, lower[] = {-2, -2}, upper[] = {2, 2};
        nlopt_opt opt = nlopt_create(NLOPT_LD_SLSQP, 2);
        assert(opt);
        assert(nlopt_set_min_objective(opt, objective2, &calls) > 0);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_add_equality_constraint(opt, equality2, NULL, 1e-8) > 0);
        assert(nlopt_add_inequality_constraint(opt, inequality2, NULL, 1e-8) > 0);
        assert(nlopt_set_maxeval(opt, budget) > 0);
        nlopt_result result = nlopt_optimize(opt, x, &value);
        assert(result == (budget <= 5 ? NLOPT_MAXEVAL_REACHED : NLOPT_ROUNDOFF_LIMITED));
        assert(calls == (budget <= 5 ? budget : 5));
        if (budget == 1) {
            assert(x[0] == 0 && x[1] == 0 && value == 0);
        } else {
            assert(fabs(x[0] - 1) < 1e-12 && fabs(x[1] - 0.25) < 1e-12);
            assert(fabs(value - 1.0625) < 1e-12);
        }
        nlopt_destroy(opt);
    }
    return 0;
}
