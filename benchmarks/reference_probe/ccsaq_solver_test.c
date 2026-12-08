#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int calls;
static double trace[200][2];

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient && calls < 200);
    trace[calls][0] = x[0];
    trace[calls++][1] = x[1];
    gradient[0] = 2 * (x[0] - 0.1);
    gradient[1] = 2 * (x[1] - 0.2);
    return (x[0] - 0.1) * (x[0] - 0.1) +
           (x[1] - 0.2) * (x[1] - 0.2);
}

static double constraint1(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient);
    gradient[0] = -1;
    gradient[1] = -1;
    return 1 - x[0] - x[1];
}

static double constraint2(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient);
    gradient[0] = 1;
    gradient[1] = 0;
    return x[0] - 0.8;
}

static void check(int kind)
{
    static const int expected_result[] = {5, 5, 3, 4, 2};
    static const int expected_calls[] = {40, 40, 15, 15, 5};
    static const double expected_points[][2] = {
        {0.1, 0.2},
        {0.44999948634450454, 0.55000050940605483},
        {0.45001819755450956, 0.54998179834896688},
        {0.45001819755450956, 0.54998179834896688},
        {0.44334695461566376, 0.55679657018442719}
    };
    static const double constrained_trace[][2] = {
        {0, 0},
        {0.48998886041406325, 1.4966629534713545},
        {0.42513473561666903, 0.66239202324692636},
        {0.79570914462486353, 0.20858167566018088},
        {0.44334695461566376, 0.55679657018442719},
        {0.48759647625223074, 0.51241023528784158},
        {0.44935611524510594, 0.55064401366409255},
        {0.45778954418115825, 0.54221047631790187},
        {0.45020019058163258, 0.54979980190625111},
        {0.45001819755450956, 0.54998179834896688}
    };
    static const double unconstrained_trace[][2] = {
        {0, 0}, {0.8, 1.6},
        {0.090909090909090912, 0.18181818181818182},
        {0.1735537190082645, 0.34710743801652899},
        {0.099173553719008267, 0.19834710743801653}
    };
    nlopt_opt opt = nlopt_create(NLOPT_LD_CCSAQ, 2);
    assert(opt);
    double lower[] = {-2, -2}, upper[] = {2, 2};
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    if (kind != 0) {
        assert(nlopt_add_inequality_constraint(opt, constraint1, NULL, 1e-8) > 0);
        assert(nlopt_add_inequality_constraint(opt, constraint2, NULL, 1e-8) > 0);
    }
    assert(nlopt_set_maxeval(opt, 40) > 0);
    if (kind == 2) assert(nlopt_set_ftol_rel(opt, 1e-8) > 0);
    if (kind == 3) assert(nlopt_set_xtol_abs1(opt, 1e-6) > 0);
    if (kind == 4) assert(nlopt_set_stopval(opt, 0.26) > 0);
    double x[] = {0, 0}, value = 0;
    calls = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == expected_result[kind] && calls == expected_calls[kind]);
    for (int j = 0; j < 2; ++j)
        assert(fabs(x[j] - expected_points[kind][j]) < 1e-9);
    int count = kind == 0 || kind == 4 ? 5 : 10;
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace[i][j] -
                        (kind == 0 ? unconstrained_trace[i][j] :
                                     constrained_trace[i][j])) < 1e-9);
    nlopt_destroy(opt);
}

int main(void)
{
    for (int i = 0; i < 5; ++i) check(i);
    return 0;
}
