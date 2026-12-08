#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct trace {
    int calls;
    double points[20][2];
};

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    struct trace *trace = data;
    assert(n == 2 && !gradient && trace->calls < 20);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    return (x[0] - 0.25) * (x[0] - 0.25) +
           3 * (x[1] + 0.5) * (x[1] + 0.5);
}

static double inequality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && !gradient);
    return 0.2 - x[0] - x[1];
}

static double equality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && !gradient);
    return x[0] - x[1] - 0.5;
}

static void check(int constrained, const double expected[15][2],
                  const double expected_x[2], double expected_value)
{
    struct trace trace = {0};
    nlopt_opt opt = nlopt_create(NLOPT_LN_COBYLA, 2);
    assert(opt);
    double lower[] = {-1.0, -2.0}, upper[] = {2.0, 1.0};
    double steps[] = {0.5, 0.25};
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_initial_step(opt, steps) > 0);
    assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
    if (constrained) {
        assert(nlopt_add_inequality_constraint(opt, inequality, NULL, 1e-8) > 0);
        assert(nlopt_add_equality_constraint(opt, equality, NULL, 1e-8) > 0);
    }
    assert(nlopt_set_maxeval(opt, 15) > 0);
    double x[] = {1, 0.5}, value = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == NLOPT_MAXEVAL_REACHED && trace.calls == 15);
    assert(fabs(value - expected_value) < 1e-12);
    for (int j = 0; j < 2; ++j) assert(fabs(x[j] - expected_x[j]) < 1e-12);
    for (int i = 0; i < trace.calls; ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace.points[i][j] - expected[i][j]) < 1e-12);
    nlopt_destroy(opt);
}

static void check_initial_swaps(void)
{
    struct trace trace = {0};
    nlopt_opt opt = nlopt_create(NLOPT_LN_COBYLA, 2);
    assert(opt);
    double lower[] = {-1.0, -2.0}, upper[] = {2.0, 1.0};
    double steps[] = {0.5, 0.25};
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_initial_step(opt, steps) > 0);
    assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 3) > 0);
    double x[] = {-1.0, -0.75}, value = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    const double expected[][2] = {{-1.0, -0.75}, {-0.5, -0.75}, {-0.5, -0.5}};
    assert(result == NLOPT_MAXEVAL_REACHED && trace.calls == 3);
    assert(fabs(value - 0.5625) < 1e-12);
    assert(fabs(x[0] + 0.5) < 1e-12 && fabs(x[1] + 0.5) < 1e-12);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace.points[i][j] - expected[i][j]) < 1e-12);
    nlopt_destroy(opt);
}

int main(void)
{
    const double unconstrained[15][2] = {
        {1, 0.5}, {1.5, 0.5}, {1, 0.75},
        {0.7450988048491336, 0.28492711659145642},
        {0.41126595299973506, 0.098811811588013998},
        {-0.082945134594565428, 0.13674399086517472},
        {0.41894328060312569, -0.15115871599517444},
        {0.5024524509698296, -0.3976471632217457},
        {0.9876289407409129, -0.45807020057797665},
        {0.093388159471968379, -0.54140599375169329},
        {0.19012265957998026, -0.65666921044380744},
        {-0.1340861511918125, -0.48955177987268994},
        {0.19620158527488482, -0.50585884381436286},
        {0.23964408043714042, -0.44725477054706042},
        {0.30847878340575319, -0.53333078759288777}
    };
    const double constrained[15][2] = {
        {1, 0.5}, {1.5, 0.5}, {1, 0.75},
        {0.77639320225002106, 0.27639320225002101},
        {0.55278640450004213, 0.052786404500042017},
        {0.34999999999999998, -0.14999999999999983},
        {0.27860940790193611, -0.11234922859163117},
        {0.38979704244841268, -0.16193525632130754},
        {0.47017256962167353, -0.17144717675353041},
        {0.55442868270401979, -0.16716730295422771},
        {0.38878927671633678, -0.17875217932832729},
        {0.35000000000000003, -0.15000000000000002},
        {0.30429968078156844, -0.15797860575981001},
        {0.35288997381931025, -0.15712074444716864},
        {0.34347034217939421, -0.15058509404589376}
    };
    const double x0[] = {0.19620158527488482, -0.50585884381436286};
    const double x1[] = {0.35000000000000003, -0.15000000000000002};
    check(0, unconstrained, x0, 0.0029972475794587832);
    check(1, constrained, x1, 0.37749999999999995);
    check_initial_swaps();
    return 0;
}
