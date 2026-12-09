#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct trace {
    int calls;
    double x[256][2];
};

static double function(unsigned n, const double *x, double *g, void *data)
{
    struct trace *trace = data;
    assert(n == 2 && g && trace->calls < 256);
    trace->x[trace->calls][0] = x[0];
    trace->x[trace->calls++][1] = x[1];
    double a = x[0] - 0.2, b = x[1] - 0.7;
    g[0] = 2*a;
    g[1] = 8*b;
    return a*a + 4*b*b;
}

int main(void)
{
    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    assert(major == 2 && minor == 11 && patch == 0);
    const nlopt_algorithm algorithms[] = {
        NLOPT_LD_LBFGS, NLOPT_LD_VAR1, NLOPT_LD_VAR2,
        NLOPT_LD_TNEWTON, NLOPT_LD_TNEWTON_RESTART,
        NLOPT_LD_TNEWTON_PRECOND, NLOPT_LD_TNEWTON_PRECOND_RESTART
    };
    const int budgets[] = {1, 2, 5, 20};
    const int calls[][4] = {
        {1, 2, 5, 7}, {1, 2, 5, 12}, {1, 2, 5, 12},
        {1, 3, 5, 10}, {1, 2, 7, 7}, {1, 3, 5, 7}, {1, 2, 6, 6}
    };
    const int status[][4] = {
        {5, 5, 5, 1}, {5, 5, 5, 1}, {5, 5, 5, 1},
        {5, 5, 5, 1}, {5, 5, 1, 1}, {5, 5, 5, 1}, {5, 5, 1, 1}
    };
    const double after_five[][2] = {
        {0.20039649958093236, 0.70064944910090821},
        {0.14829723303655412, 0.6193801510148681},
        {0.14829723303655412, 0.6193801510148681},
        {0.22325727064319167, 0.74263832603915014},
        {0.20000000031564497, 0.6999999996530325},
        {0.20000000036461774, 0.7000000035732693},
        {0.19999999987451234, 0.69999999999602769}
    };
    for (int a = 0; a < 7; ++a)
        for (int b = 0; b < 4; ++b) {
            double x[] = {0.8, 1.8}, lower[] = {-1, 0}, upper[] = {1, 2}, value;
            struct trace trace = {0};
            nlopt_opt opt = nlopt_create(algorithms[a], 2);
            assert(opt && nlopt_set_lower_bounds(opt, lower) > 0 && nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_min_objective(opt, function, &trace) > 0);
            assert(nlopt_set_maxeval(opt, budgets[b]) > 0);
            int result = nlopt_optimize(opt, x, &value);
            assert(result == status[a][b]);
            assert(trace.calls == calls[a][b] && nlopt_get_numevals(opt) == trace.calls);
            assert(fabs(trace.x[0][0] - 0.8) < 1e-14);
            assert(fabs(trace.x[0][1] - 1.8) < 1e-14);
            if (trace.calls >= 2 && (a == 3 || a == 5)) {
                assert(fabs(trace.x[1][0] - 0.79999999572734537) < 1e-10);
                assert(fabs(trace.x[1][1] - 1.799999968667199) < 1e-10);
            } else if (trace.calls >= 2) {
                assert(fabs(trace.x[1][0] - 0.55454545454545456) < 1e-12);
                assert(fabs(trace.x[1][1]) < 1e-12);
            }
            if (budgets[b] == 5) {
                assert(fabs(x[0] - after_five[a][0]) < 1e-9);
                assert(fabs(x[1] - after_five[a][1]) < 1e-9);
            }
            assert(fabs(value - function(2, x, (double[2]){0}, &(struct trace){0})) < 1e-12);
            nlopt_destroy(opt);
        }
    double x[] = {0.8, 1.8}, value;
    struct trace trace = {0};
    nlopt_opt legacy = nlopt_create(NLOPT_LD_LBFGS_NOCEDAL, 2);
    assert(legacy && nlopt_set_min_objective(legacy, function, &trace) > 0);
    assert(nlopt_set_maxeval(legacy, 5) > 0);
    assert(nlopt_optimize(legacy, x, &value) == NLOPT_INVALID_ARGS);
    assert(trace.calls == 0 && nlopt_get_numevals(legacy) == 0);
    nlopt_destroy(legacy);
}
