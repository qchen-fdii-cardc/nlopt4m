#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct trace {
    int calls;
    double points[256][2];
};

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    struct trace *trace = data;
    assert(n == 2 && trace->calls < 256);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    if (gradient) {
        gradient[0] = 2 * x[0];
        gradient[1] = 2 * x[1];
    }
    return x[0] * x[0] + x[1] * x[1];
}

static double equality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2);
    if (gradient) { gradient[0] = 0; gradient[1] = 1; }
    return x[1] - 0.25;
}

static double inequality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2);
    if (gradient) { gradient[0] = -1; gradient[1] = 0; }
    return 1 - x[0];
}

static double impossible(unsigned n, const double *x, double *gradient, void *data)
{
    (void)x; (void)data;
    assert(n == 2);
    if (gradient) { gradient[0] = 0; gradient[1] = 0; }
    return 1;
}

int main(void)
{
    for (int kind = 0; kind < 2; ++kind) {
        const int budgets[] = {1, 2, 5, 10, 20, 80};
        const int expected_calls[][6] = {{18, 3, 6, 11, 21, 81},
                                         {10, 3, 6, 10, 21, 81}};
        const double expected_x[][6] = {
            {4.9999975002575459e-7, 0, 4.9999975002575459e-7,
             4.9999975002575459e-7, 4.9999975002575459e-7, 0.0055280789151609996},
            {1.0000000000000004, 0, 0.99999999999999989, 1.0000000000000004,
             0.99999999999999922, 0.99999999999999878}
        };
        const double expected_y[][6] = {
            {1.2499993750643865e-7, 0, 1.2499993750643865e-7,
             1.2499993750643865e-7, 1.2499993750643865e-7, 0.0013820197287902499},
            {1.2589018065802791e-7, 0, 2.5e-7, 1.2589018065802791e-7,
             1.499992311461234e-6, 0.22369121901891947}
        };
        for (int b = 0; b < 6; ++b) {
            double x[] = {0, 0}, value, lower[] = {-2, -2}, upper[] = {2, 2};
            struct trace trace = {0};
            nlopt_opt opt = nlopt_create(kind ? NLOPT_AUGLAG_EQ : NLOPT_AUGLAG, 2);
            nlopt_opt local = nlopt_create(NLOPT_LD_SLSQP, 2);
            assert(opt && local);
            assert(nlopt_set_xtol_rel(local, 0.05) > 0);
            assert(nlopt_set_local_optimizer(opt, local) > 0);
            assert(nlopt_set_lower_bounds(opt, lower) > 0);
            assert(nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_maxeval(opt, budgets[b]) > 0);
            assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
            assert(nlopt_add_equality_constraint(opt, equality, NULL, 1e-8) > 0);
            assert(nlopt_add_inequality_constraint(opt, inequality, NULL, 1e-8) > 0);
            int status = nlopt_optimize(opt, x, &value);
            assert(status == NLOPT_MAXEVAL_REACHED);
            assert(trace.calls == expected_calls[kind][b]);
            assert(nlopt_get_numevals(opt) == trace.calls);
            assert(fabs(x[0] - expected_x[kind][b]) < 1e-11);
            assert(fabs(x[1] - expected_y[kind][b]) < 1e-11);
            assert(fabs(value - (x[0] * x[0] + x[1] * x[1])) < 1e-11);
            assert(trace.points[0][0] == 0 && trace.points[0][1] == 0);
            assert(trace.points[1][0] == 0 && trace.points[1][1] == 0);
            if (budgets[b] > 2 || budgets[b] == 1) {
                assert(fabs(trace.points[2][0] - (kind ? 1.0 : 1e-6)) < 1e-12);
                assert(fabs(trace.points[2][1] - 2.5e-7) < 1e-12);
            }
            nlopt_destroy(local);
            nlopt_destroy(opt);
        }
    }
    {
        double x[] = {0, 0}, value, lower[] = {-2, -2}, upper[] = {2, 2};
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_AUGLAG_EQ, 2);
        nlopt_opt local = nlopt_create(NLOPT_LD_SLSQP, 2);
        assert(opt && local);
        assert(nlopt_set_xtol_rel(local, 0.05) > 0);
        assert(nlopt_set_local_optimizer(opt, local) > 0);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_maxeval(opt, 80) > 0);
        assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
        assert(nlopt_add_equality_constraint(opt, equality, NULL, 1e-8) > 0);
        assert(nlopt_add_inequality_constraint(opt, impossible, NULL, 1e-8) > 0);
        int status = nlopt_optimize(opt, x, &value);
        assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 81);
        assert(x[0] == 0 && fabs(x[1] - 1.25e-7) < 1e-12);
        assert(fabs(value - 1.5625e-14) < 1e-20);
        nlopt_destroy(local);
        nlopt_destroy(opt);
    }
    {
        double x[] = {2, 0}, value, lower[] = {-2, -2}, upper[] = {2, 2};
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_AUGLAG, 2);
        nlopt_opt local = nlopt_create(NLOPT_LD_SLSQP, 2);
        assert(opt && local);
        assert(nlopt_set_xtol_rel(local, 0.05) > 0);
        assert(nlopt_set_local_optimizer(opt, local) > 0);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_maxeval(opt, 80) > 0);
        assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
        int status = nlopt_optimize(opt, x, &value);
        assert(status == NLOPT_ROUNDOFF_LIMITED);
        assert(isinf(value) && x[0] == 2 && x[1] == 0);
        assert(trace.calls == 4 && nlopt_get_numevals(opt) == trace.calls);
        nlopt_destroy(local);
        nlopt_destroy(opt);
    }
}
