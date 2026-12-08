#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int samples;
static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n >= 2 && gradient == NULL);
    ++samples;
    return (x[0]-0.3)*(x[0]-0.3) + 2*(x[1]+0.4)*(x[1]+0.4)
           + 0.3*x[0]*x[1];
}

static double outside_objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient == NULL);
    return -x[0] - x[1];
}

static void check_clipped_initial_best(void)
{
    double x[] = {0, 0}, lo[] = {0, 0}, hi[] = {0.1, 0.1};
    double step[] = {0.5, 0.5}, minf;
    nlopt_opt opt = nlopt_create(NLOPT_LN_NEWUOA_BOUND, 2);
    assert(opt);
    assert(nlopt_set_lower_bounds(opt, lo) > 0);
    assert(nlopt_set_upper_bounds(opt, hi) > 0);
    assert(nlopt_set_initial_step(opt, step) > 0);
    assert(nlopt_set_min_objective(opt, outside_objective, NULL) > 0);
    assert(nlopt_set_maxeval(opt, 5) > 0);
    assert(nlopt_optimize(opt, x, &minf) == NLOPT_MAXEVAL_REACHED);
    assert(x[0] == 0.5 && x[1] == 0 && fabs(minf + 0.1) < 1e-12);
    nlopt_destroy(opt);
}

static void run(int bounded, int fixed, int limit)
{
    const unsigned n = fixed ? 3 : 2;
    double x[] = {0.1, -0.2, 0.4}, minf;
    double lower[] = {-0.3, -0.6, 0.4}, upper[] = {0.6, 0.4, 0.4};
    double steps[] = {0.5, 0.7, 0.2};
    nlopt_opt opt = nlopt_create(bounded ? NLOPT_LN_NEWUOA_BOUND : NLOPT_LN_NEWUOA, n);
    assert(opt);
    if (bounded) {
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
    }
    assert(nlopt_set_initial_step(opt, steps) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    assert(nlopt_set_maxeval(opt, limit) > 0);
    assert(nlopt_set_xtol_abs1(opt, 1e-6) > 0);
    samples = 0;
    int result = nlopt_optimize(opt, x, &minf);
    assert(result == (limit == 15 ? NLOPT_MAXEVAL_REACHED : NLOPT_SUCCESS));
    assert(samples == (limit == 15 ? 15 : 29));
    double expected_x = limit == 100 ? 0.36409607395275734 :
                        bounded ? 0.36607681358365451 : 0.36406379088734991;
    double expected_y = limit == 100 ? -0.42730720560217927 :
                        bounded ? -0.42779257682526167 : -0.42734863882490487;
    assert(fabs(x[0] - expected_x) < (limit == 100 ? 1e-5 : 1e-10));
    assert(fabs(x[1] - expected_y) < (limit == 100 ? 1e-5 : 1e-10));
    assert(fabs(minf - (-0.041074589127686426)) < 1e-4);
    if (fixed) assert(x[2] == 0.4);
    nlopt_destroy(opt);
}

int main(void)
{
    run(0, 0, 15);
    run(1, 0, 15);
    run(1, 1, 15);
    run(0, 0, 100);
    run(1, 0, 100);
    check_clipped_initial_best();
    return 0;
}
