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
    assert(n == 2 && !gradient && trace->calls < 256);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    return (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7);
}

static double inequality(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 2 && !gradient);
    if (data) ++*(int *)data;
    return 0.5 - x[0];
}

static double second_inequality(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 2 && !gradient);
    ++*(int *)data;
    return 0.8 - x[1];
}

static double constant_objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)objective(n, x, gradient, data);
    return 1.0;
}

static double impossible(unsigned n, const double *x, double *gradient, void *data)
{
    (void)x;
    assert(n == 2 && !gradient);
    ++*(int *)data;
    return 1.0;
}

int main(void)
{
    for (int constrained = 0; constrained < 2; ++constrained) {
        const int budgets[] = {1, 2, 3, 5, 10, 20, 80};
        const int calls[][7] = {{3, 3, 3, 5, 10, 20, 80}, {1, 1, 1, 2, 5, 9, 23}};
        const double expected_x[][7] = {
            {0.000244140625, 0.000244140625, 0.000244140625, 0.499755859375,
             0.499755859375, 0.141845703125, 0.173095703125},
            {0.8, 0.8, 0.8, 0.999755859375, 0.750244140625, 0.500244140625, 0.500244140625}
        };
        const double expected_y[][7] = {
            {1.000244140625, 1.000244140625, 1.000244140625, 0.499755859375,
             0.499755859375, 0.737060546875, 0.680908203125},
            {1.8, 1.8, 1.8, 0.999755859375, 0.250244140625, 0.750244140625, 0.750244140625}
        };
        for (int i = 0; i < 7; ++i) {
            double x[] = {0.8, 1.8}, value;
            double lower[] = {-1, 0}, upper[] = {1, 2};
            struct trace trace = {0};
            nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
            assert(opt);
            assert(nlopt_set_lower_bounds(opt, lower) > 0);
            assert(nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
            if (constrained)
                assert(nlopt_add_inequality_constraint(opt, inequality, NULL, 1e-8) > 0);
            assert(nlopt_set_maxeval(opt, budgets[i]) > 0);
            int status = nlopt_optimize(opt, x, &value);
            int failed = constrained && budgets[i] <= 3;
            assert(status == (failed ? NLOPT_FAILURE : NLOPT_MAXEVAL_REACHED));
            assert(trace.calls == calls[constrained][i]);
            assert(nlopt_get_numevals(opt) == trace.calls);
            assert(fabs(x[0] - expected_x[constrained][i]) < 1e-12);
            assert(fabs(x[1] - expected_y[constrained][i]) < 1e-12);
            if (failed) assert(isinf(value));
            else assert(fabs(value - ((x[0] - 0.2) * (x[0] - 0.2) +
                                      (x[1] - 0.7) * (x[1] - 0.7))) < 1e-12);
            if (budgets[i] == 20 && constrained) {
                assert(trace.points[0][0] == 0.999755859375);
                assert(trace.points[6][0] == 0.500244140625);
                assert(trace.points[6][1] == 0.750244140625);
            } else if (budgets[i] == 20) {
                assert(trace.points[0][0] == 0.000244140625);
                assert(trace.points[5][0] == 0.354736328125);
                assert(trace.points[5][1] == 1.593994140625);
                assert(trace.points[10][0] == 0.141845703125);
                assert(trace.points[10][1] == 0.737060546875);
            }
            nlopt_destroy(opt);
        }
    }
    {
        double x[] = {0.8, 1.8}, value;
        double lower[] = {-1, 0}, upper[] = {1, 2};
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
        assert(nlopt_set_maxeval(opt, 80) > 0);
        assert(nlopt_set_stopval(opt, 1.0) > 0);
        int status = nlopt_optimize(opt, x, &value);
        assert(status == NLOPT_SUCCESS && trace.calls == 3);
        assert(x[0] == 0.000244140625 && x[1] == 1.000244140625);
        assert(fabs(value - 0.13004894733428959) < 1e-12);
        nlopt_destroy(opt);
    }
    {
        double x[] = {0.8, 0.25}, value;
        double lower[] = {-1, 0.25}, upper[] = {1, 0.25};
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
        assert(nlopt_set_maxeval(opt, 20) > 0);
        int status = nlopt_optimize(opt, x, &value);
        assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 20);
        assert(fabs(x[0] - 0.21168422518493801) < 1e-12 && x[1] == 0.25);
        assert(fabs(value - 0.20263652111817229) < 1e-12);
        assert(trace.points[0][0] == 0 && trace.points[1][0] == -0.5);
        nlopt_destroy(opt);
    }
    {
        double x[] = {0.8, 0.25}, value;
        double bounds[] = {0.8, 0.25};
        int constraint_calls = 0;
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, bounds) > 0);
        assert(nlopt_set_upper_bounds(opt, bounds) > 0);
        assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
        assert(nlopt_add_inequality_constraint(opt, inequality, &constraint_calls, 1e-8) > 0);
        assert(nlopt_set_maxeval(opt, 20) > 0);
        int status = nlopt_optimize(opt, x, &value);
        assert(status == NLOPT_SUCCESS && trace.calls == 1 && nlopt_get_numevals(opt) == 0);
        assert(constraint_calls == 0 && x[0] == 0.8 && x[1] == 0.25 && value == 0.5625);
        nlopt_destroy(opt);
    }
    {
        double x[] = {0.8, 1.8}, value;
        double lower[] = {-1, 0}, upper[] = {1, 2};
        int first_calls = 0, second_calls = 0;
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
        assert(nlopt_add_inequality_constraint(opt, inequality, &first_calls, 0.2) > 0);
        assert(nlopt_add_inequality_constraint(opt, second_inequality, &second_calls, 0.2) > 0);
        assert(nlopt_set_maxeval(opt, 80) > 0);
        int status = nlopt_optimize(opt, x, &value);
        assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 14);
        assert(first_calls == 80 && second_calls == 26);
        assert(x[0] == 0.500244140625 && x[1] == 0.812744140625);
        assert(fabs(value - 0.10285778522491455) < 1e-12);
        nlopt_destroy(opt);
    }
    {
        double x[] = {0.8, 1.8}, value;
        double lower[] = {-1, 0}, upper[] = {1, 2};
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, constant_objective, &trace) > 0);
        assert(nlopt_set_stopval(opt, 1.0) > 0);
        assert(nlopt_set_maxeval(opt, 5) > 0);
        assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
        assert(trace.calls == 5 && value == 1.0);
        nlopt_destroy(opt);
    }
    {
        double x[] = {0.8, 1.8}, value;
        double lower[] = {-1, 0}, upper[] = {1, 2};
        int calls = 0;
        struct trace trace = {0};
        nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
        assert(opt);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
        assert(nlopt_add_inequality_constraint(opt, impossible, &calls, 10.0) > 0);
        assert(nlopt_set_maxeval(opt, 20) > 0);
        assert(nlopt_optimize(opt, x, &value) == NLOPT_FAILURE);
        assert(calls == 20 && trace.calls == 0 && isinf(value));
        assert(x[0] == 0.8 && x[1] == 1.8);
        nlopt_destroy(opt);
    }
}
