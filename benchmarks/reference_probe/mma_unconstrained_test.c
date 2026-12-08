#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int calls;
static double points[200][2];

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient && calls < 200);
    points[calls][0] = x[0];
    points[calls++][1] = x[1];
    gradient[0] = 2 * (x[0] - 0.25);
    gradient[1] = 6 * (x[1] + 0.5);
    return (x[0] - 0.25) * (x[0] - 0.25) +
           3 * (x[1] + 0.5) * (x[1] + 0.5);
}

static void check(int kind)
{
    static const int expected_result[] = {5, 3, 4, 2};
    static const int expected_calls[] = {12, 42, 24, 10};
    static const double expected_x[][2] = {
        {0.25086699215339142, -0.5000413207466945},
        {0.25, -0.5},
        {0.25000000726124644, -0.49999999994909994},
        {0.25103361615198372, -0.4995297082698375}
    };
    static const double expected_trace[][2] = {
        {1, 1},
        {-0.13148290817867014, -1.475538527282747},
        {0.16162820349972745, 0.09704507062331591},
        {0.19064875423871822, -0.66278666305465583},
        {0.20304053506171865, -0.46073526642826351},
        {0.21011290605380512, -0.49989262617045638},
        {0.26720744524525136, -0.50099113344288249},
        {0.2511955375277497, -0.49469145195746178},
        {0.25039335285643421, -0.51837543269798569},
        {0.25103361615198372, -0.4995297082698375}
    };
    nlopt_opt opt = nlopt_create(NLOPT_LD_MMA, 2);
    assert(opt);
    double lower[] = {-2, -3}, upper[] = {2, 3};
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    assert(nlopt_set_maxeval(opt, kind == 0 ? 12 : 200) > 0);
    if (kind == 1) assert(nlopt_set_ftol_rel(opt, 1e-8) > 0);
    if (kind == 2) assert(nlopt_set_xtol_abs1(opt, 1e-6) > 0);
    if (kind == 3) assert(nlopt_set_stopval(opt, 1e-5) > 0);
    double x[] = {1, 1}, value = 0;
    calls = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == expected_result[kind] && calls == expected_calls[kind]);
    for (int j = 0; j < 2; ++j)
        assert(fabs(x[j] - expected_x[kind][j]) < 1e-12);
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(points[i][j] - expected_trace[i][j]) < 1e-12);
    nlopt_destroy(opt);
}

int main(void)
{
    for (int i = 0; i < 4; ++i) check(i);
    return 0;
}
