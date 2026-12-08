#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int calls;
static double points[20][2];

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && !gradient && calls < 20);
    points[calls][0] = x[0];
    points[calls++][1] = x[1];
    return (x[0] - 0.25) * (x[0] - 0.25) +
           3 * (x[1] + 0.5) * (x[1] + 0.5);
}

static void check(int kind)
{
    nlopt_opt opt = nlopt_create(NLOPT_LN_COBYLA, 2);
    assert(opt);
    double lower[] = {-1.0, kind == 1 ? 0.5 : -2.0};
    double upper[] = {2.0, kind == 1 ? 0.5 : 1.0};
    double steps[] = {kind == 0 ? -0.5 : 0.5, 0.25};
    if (kind == 2) {
        lower[0] = lower[1] = -HUGE_VAL;
        upper[0] = upper[1] = HUGE_VAL;
    }
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_initial_step(opt, steps) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    assert(nlopt_set_maxeval(opt, 15) > 0);
    double x[] = {1, 0.5}, value = 0;
    calls = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    const double expected[3][6][2] = {
        {{1, 0.5}, {1.5, 0.5}, {1, 0.25},
         {0.69697839236857184, 0.051142069991875316},
         {0.6377247448283061, -0.19709622542866106},
         {0.18676561514859263, -0.30507291661536506}},
        {{1, 0.5}, {1.5, 0.5}, {0.5, 0.5},
         {0, 0.5}, {0.25, 0.5}, {0, 0.5}},
        {{1, 0.5}, {1.5, 0.5}, {1, 0.75},
         {0.7450988048491336, 0.28492711659145642},
         {0.41126595299973506, 0.098811811588013998},
         {-0.082945134594565428, 0.13674399086517472}}
    };
    const double final[][2] = {
        {0.26607334017642159, -0.48391584187776354},
        {0.25, 0.5},
        {0.19620158527488482, -0.50585884381436286}
    };
    const double values[] = {0.0010344526919302836, 3, 0.0029972475794587832};
    assert(result == NLOPT_MAXEVAL_REACHED && calls == 15);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(points[i][j] - expected[kind][i][j]) < 1e-12);
    for (int j = 0; j < 2; ++j) assert(fabs(x[j] - final[kind][j]) < 1e-12);
    assert(fabs(value - values[kind]) < 1e-12);
    nlopt_destroy(opt);
}

int main(void)
{
    for (int i = 0; i < 3; ++i) check(i);
    return 0;
}
