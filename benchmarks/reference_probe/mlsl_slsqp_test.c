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
        gradient[0] = 2 * (x[0] - 0.2);
        gradient[1] = 6 * (x[1] - 0.7);
    }
    return (x[0] - 0.2) * (x[0] - 0.2) + 3 * (x[1] - 0.7) * (x[1] - 0.7);
}

static double origin(unsigned n, const double *x, double *gradient, void *data)
{
    struct trace *trace = data;
    assert(n == 2 && trace->calls < 256);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    if (gradient) { gradient[0] = 2 * x[0]; gradient[1] = 2 * x[1]; }
    return x[0] * x[0] + x[1] * x[1];
}

int main(void)
{
    for (int kind = 0; kind < 2; ++kind) {
        const int budgets[] = {5, 10, 15, 80};
        const double expected_x[][4] = {
            {0.46398788362281018, 0.24196790608096819, 0.2, 0.2},
            {0.6875, 0.4865129156517306, 0.2, 0.2}
        };
        const double expected_y[][4] = {
            {1.1973169683940732, 0.69383119702977469, 0.7, 0.7},
            {0.4375, 0.75959468645555994, 0.7, 0.7}
        };
        for (int i = 0; i < 4; ++i) {
            int budget = budgets[i];
            double x[] = {0.8, 1.8}, value;
            double lower[] = {-1, 0}, upper[] = {1, 2};
            struct trace trace = {0};
            nlopt_opt opt = nlopt_create(kind ? NLOPT_GD_MLSL_LDS : NLOPT_GD_MLSL, 2);
            nlopt_opt local = nlopt_create(NLOPT_LD_SLSQP, 2);
            assert(opt && local);
            assert(nlopt_set_xtol_rel(local, 0.05) > 0);
            assert(nlopt_set_local_optimizer(opt, local) > 0);
            assert(nlopt_set_lower_bounds(opt, lower) > 0);
            assert(nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_maxeval(opt, budget) > 0);
            assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
            nlopt_srand(42);
            int status = nlopt_optimize(opt, x, &value);
            assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == budget);
            assert(nlopt_get_numevals(opt) == trace.calls);
            assert(fabs(x[0] - expected_x[kind][i]) < 1e-12);
            assert(fabs(x[1] - expected_y[kind][i]) < 1e-12);
            assert(fabs(value - ((x[0] - 0.2) * (x[0] - 0.2) +
                                  3 * (x[1] - 0.7) * (x[1] - 0.7))) < 1e-12);
            if (budget == 80) {
                assert(fabs(trace.points[2][0] - expected_x[kind][0]) < 1e-12);
                assert(fabs(trace.points[5][0] - expected_x[kind][0]) < 1e-12);
                assert(fabs(trace.points[7][0] - expected_x[kind][1]) < 1e-12);
                assert(fabs(trace.points[7][1] - expected_y[kind][1]) < 1e-12);
                assert(fabs(trace.points[12][0] - 0.2) < 1e-12);
                assert(fabs(trace.points[12][1] - 0.7) < 1e-12);
            }
            nlopt_destroy(local);
            nlopt_destroy(opt);
        }
    }
    {
        double x[] = {0.8, 1.8}, value;
        double lower[] = {-1, -2}, upper[] = {1, 2};
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_GD_MLSL, 2);
        nlopt_opt local = nlopt_create(NLOPT_LD_SLSQP, 2);
        assert(opt && local);
        assert(nlopt_set_xtol_rel(local, 0.05) > 0);
        assert(nlopt_set_local_optimizer(opt, local) > 0);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_maxeval(opt, 80) > 0);
        assert(nlopt_set_min_objective(opt, origin, &trace) > 0);
        nlopt_srand(42);
        int status = nlopt_optimize(opt, x, &value);
        assert(status == NLOPT_ROUNDOFF_LIMITED && trace.calls == 9);
        assert(nlopt_get_numevals(opt) == trace.calls);
        assert(x[0] == 0.8 && x[1] == 1.8 && fabs(value - 3.88) < 1e-12);
        nlopt_destroy(local);
        nlopt_destroy(opt);
    }
}
