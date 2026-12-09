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

static double constraint(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && !gradient);
    ++*calls;
    return 0.5 - x[0];
}

int main(void)
{
    const int expected_calls[2][2] = {{29, 23}, {23, 23}};
    const double expected_x[2][2] = {
        {0.22222222222222232, 0.66666666666666652},
        {0.22222222222222232, 0.59259259259259256}
    };
    const double expected_y[2] = {0.70370370370370372, 0.77777777777777779};
    const double first_x[] = {0.0, 2.0/3.0, -2.0/3.0, 0.0, 0.0};
    const double first_y[] = {1.0, 1.0, 1.0, 5.0/3.0, 1.0/3.0};
    for (int algorithm = 0; algorithm < 2; ++algorithm) {
        for (int constrained = 0; constrained < 2; ++constrained) {
            double x[] = {0.8, 1.8}, value;
            double lower[] = {-1, 0}, upper[] = {1, 2};
            int calls = 0;
            struct trace trace = {0};
            nlopt_opt opt = nlopt_create(algorithm ? NLOPT_GN_ORIG_DIRECT_L : NLOPT_GN_ORIG_DIRECT, 2);
            assert(opt);
            assert(nlopt_set_lower_bounds(opt, lower) > 0);
            assert(nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
            if (constrained)
                assert(nlopt_add_inequality_constraint(opt, constraint, &calls, 0.1) > 0);
            assert(nlopt_set_maxeval(opt, 20) > 0);
            assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
            assert(trace.calls == expected_calls[algorithm][constrained]);
            assert(nlopt_get_numevals(opt) == trace.calls);
            assert(calls == (constrained ? trace.calls : 0));
            assert(fabs(x[0] - expected_x[algorithm][constrained]) < 1e-12);
            assert(fabs(x[1] - expected_y[constrained]) < 1e-12);
            assert(fabs(value - ((x[0] - 0.2) * (x[0] - 0.2) +
                                  (x[1] - 0.7) * (x[1] - 0.7))) < 1e-12);
            for (int i = 0; i < 5; ++i) {
                assert(fabs(trace.points[i][0] - first_x[i]) < 1e-12);
                assert(fabs(trace.points[i][1] - first_y[i]) < 1e-12);
            }
            nlopt_destroy(opt);
        }
    }
}
