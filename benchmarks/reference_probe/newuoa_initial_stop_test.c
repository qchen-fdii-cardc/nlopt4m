#include <assert.h>
#include <math.h>
#include "newuoa.c"

static int calls;
static double last[3];
static int constant_objective;

static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 3);
    ++calls;
    for (int i = 0; i < n; ++i) last[i] = x[i];
    if (constant_objective) return 1;
    return (x[0]-0.3)*(x[0]-0.3) + 2*(x[1]+0.4)*(x[1]+0.4)
           + 3*(x[2]-0.2)*(x[2]-0.2) + 0.4*x[0]*x[1];
}

static void run(int maxeval, double target, int bounded, int constant,
                nlopt_result expected, int expected_calls, const double *last_x)
{
    int evaluations = 0, force = 0;
    double x[] = {0.1, -0.2, 0.3}, minf;
    double lower[] = {-0.1, -0.4, 0.1}, upper[] = {0.3, 0, 0.5};
    nlopt_stopping stop = {0};
    stop.n = 3; stop.minf_max = target; stop.nevals_p = &evaluations;
    stop.maxeval = maxeval; stop.force_stop = &force;
    calls = 0; constant_objective = constant;
    nlopt_result result = newuoa(3, 10, x, bounded ? lower : NULL,
                                 bounded ? upper : NULL, 0.5, &stop, &minf,
                                 objective, NULL);
    assert(result == expected && calls == expected_calls && evaluations == calls);
    for (int i = 0; i < 3; ++i) assert(fabs(last[i] - last_x[i]) < 1e-12);
}

int main(void)
{
    const double second[] = {0.6, -0.2, 0.3};
    const double eighth[] = {0.6, -0.7, 0.3};
    const double bounded_second[] = {0.3, -0.2, 0.3};
    run(2, -HUGE_VAL, 0, 0, NLOPT_MAXEVAL_REACHED, 2, second);
    run(10, 0.14, 0, 0, NLOPT_MINF_MAX_REACHED, 8, eighth);
    run(2, 1, 0, 1, NLOPT_MAXEVAL_REACHED, 2, second);
    run(10, 0.1, 1, 0, NLOPT_MINF_MAX_REACHED, 2, bounded_second);
    run(2, 0.1, 1, 0, NLOPT_MINF_MAX_REACHED, 2, bounded_second);
    return 0;
}
