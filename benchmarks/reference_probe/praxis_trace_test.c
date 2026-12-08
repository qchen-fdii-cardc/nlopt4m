#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct trace {
    int calls;
    double points[200][2];
};

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    struct trace *trace = data;
    assert(n == 2 && gradient == NULL);
    assert(trace->calls < 200);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    return (x[0] - 0.25) * (x[0] - 0.25) +
           3.0 * (x[1] + 0.5) * (x[1] + 0.5);
}

static void check(int bounded, int fixed, int maxeval, double stopval, double xtol,
                  int expected_result, int expected_calls, const double expected_x[2],
                  double expected_value, const double (*expected_points)[2], int count)
{
    struct trace trace = {0};
    nlopt_opt opt = nlopt_create(NLOPT_LN_PRAXIS, 2);
    assert(opt);
    if (bounded) {
        double lower[] = {-2, fixed ? 1 : -3}, upper[] = {2, fixed ? 1 : 3};
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
    }
    assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
    assert(nlopt_set_initial_step1(opt, 1.0) > 0);
    assert(nlopt_set_maxeval(opt, maxeval) > 0);
    if (stopval >= 0) assert(nlopt_set_stopval(opt, stopval) > 0);
    if (xtol > 0) assert(nlopt_set_xtol_abs1(opt, xtol) > 0);
    if (xtol < 0) assert(nlopt_set_ftol_abs(opt, -xtol) > 0);
    nlopt_srand(42);
    double x[] = {1, 1}, value = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == expected_result && trace.calls == expected_calls);
    assert(fabs(value - expected_value) < 1e-12);
    for (int j = 0; j < 2; ++j) assert(fabs(x[j] - expected_x[j]) < 1e-10);
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace.points[i][j] - expected_points[i][j]) < 1e-10);
    if (!bounded && maxeval == 60 && stopval < 0 && xtol == 0) {
        const double late[][2] = {
            {0.5, -0.75}, {0.375, -0.5}, {0.28125, -0.5},
            {0.26171875, -0.5078125}, {0.251953125, -0.501953125},
            {0.50000000000003919, -0.75000011589533488}
        };
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 2; ++j)
                assert(fabs(trace.points[55 + i][j] - late[i][j]) < 1e-11);
    }
    nlopt_destroy(opt);
}

int main(void)
{
    const double unbounded[][2] = {
        {1, 1}, {1.0001726334915007, 1}, {0.99982736650849935, 1},
        {0.24999999999935674, 1}, {0.24999999999935674, 1.0001258271980473},
        {0.24999999999935674, 0.99987417280195257}, {0.24999999999935674, 0},
        {0.24987791478569568, 0}, {0.24999999999981143, 0},
        {0.25000000000026612, -1}, {0.24999999999981143, 0},
        {0.24999999999981143, 3.0517578124976981e-05},
        {0.24999999999981143, -3.0517578124976981e-05},
        {0.24999999999969774, -0.50000000000045841},
        {0.25009128374736905, -0.50000000000045841},
        {0.25000000000017009, -0.50000000000045841},
        {0.25000000000017009, -0.50009128374812972},
        {0.25000000000017009, -0.50000000000000011},
        {0.25004897512818669, -0.4999524810604179},
        {0.24995102487120879, -0.50004751894049893},
        {0.25000000000012568, -0.50000000000004319},
        {0.2499920143783089, -0.49999558043132236},
        {0.25000798562194249, -0.50000441956876396},
        {0.25000000000002282, -0.49999999999998629},
        {0.24999558043130202, -0.50000798562180304}
    };
    const double bounded[][2] = {
        {0.99999999999999989, 1}, {1.0001189223216935, 1},
        {0.99988106824921308, 1}, {-0.84493835721461619, 1},
        {0.098532466283609746, 1}, {0.098532466283609746, 1.0001139512906376},
        {0.098532466283609746, 0.9998860454630456},
        {0.098532466283609746, -1.5092515962741329},
        {0.098199349450663748, -1.5092515962741329},
        {0.35310864314462265, -1.5092515962741329},
        {0.59639798297367819, -2.6891050090114708},
        {0.28892907798515738, -0.93884624086705426}
    };
    const double fixed[][2] = {
        {0.99999999999999989, 1}, {1.0001005775868312, 1},
        {0.99989941566881579, 1}, {-0.84493837691037565, 1},
        {0.098532454325313101, 1}, {0.098544462737371469, 1},
        {0.098556471142307395, 1}, {0.24803753815860893, 1},
        {0.24806750469661759, 1}, {0.24809747112150493, 1},
        {0.2499992930640792, 1}, {0.25196055939651785, 1}
    };
    const double optimum[] = {0.25, -0.5}, original[] = {1, 1};
    const double fixed_optimum[] = {0.25000000006405582, 1};
    check(0, 0, 60, -1, 0, NLOPT_MAXEVAL_REACHED, 61, optimum, 0, unbounded, 25);
    check(1, 0, 50, -1, 0, NLOPT_MAXEVAL_REACHED, 50, optimum, 0, bounded, 12);
    check(1, 1, 30, -1, 0, NLOPT_MAXEVAL_REACHED, 31, fixed_optimum, 6.75, fixed, 12);
    check(0, 0, 1, -1, 0, NLOPT_MAXEVAL_REACHED, 2, original, 7.3125, unbounded, 2);
    check(0, 0, 1, 100, 0, NLOPT_MAXEVAL_REACHED, 2, original, 7.3125, unbounded, 2);
    check(0, 0, 60, 1e-8, 0, NLOPT_STOPVAL_REACHED, 14, optimum, 0, unbounded, 12);
    check(0, 0, 100, -1, 1e-5, NLOPT_XTOL_REACHED, 51, optimum, 0, NULL, 0);
    check(0, 0, 100, -1, -1e-5, NLOPT_FTOL_REACHED, 50, optimum, 0, NULL, 0);
    return 0;
}
