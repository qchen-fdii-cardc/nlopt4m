#include <assert.h>
#include <math.h>
#include <nlopt.h>

static int samples;
static int dimension;
static int third_term;

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert((int)n == dimension && gradient == NULL);
    ++samples;
    double value = (x[0] - 0.25) * (x[0] - 0.25);
    if (n > 1) value += 3 * (x[1] + 0.5) * (x[1] + 0.5);
    if (third_term) value += 2 * (x[2] - 0.1) * (x[2] - 0.1);
    return value;
}

static void check(int kind)
{
    const int results[] = {
        NLOPT_MAXEVAL_REACHED, NLOPT_MAXEVAL_REACHED, NLOPT_XTOL_REACHED,
        NLOPT_MINF_MAX_REACHED, NLOPT_FTOL_REACHED, NLOPT_XTOL_REACHED,
        NLOPT_XTOL_REACHED, NLOPT_XTOL_REACHED, NLOPT_XTOL_REACHED,
        NLOPT_XTOL_REACHED, NLOPT_XTOL_REACHED, NLOPT_XTOL_REACHED,
    };
    const int calls[] = {1, 2, 20, 7, 8, 20, 20, 11, 20, 16, 23, 20};
    const double points[][2] = {
        {1, 0.5}, {1, 0.5}, {0.25, -0.5},
        {0.30894033598145565, -0.41321703178921287},
        {0.25, -0.5}, {0.5, -0.5}, {0.25, -0.5}, {0.25, 0.5},
        {0.25, -0.5}, {0.25, -0.5}, {0.25, -0.5}, {0.25, -0.5},
    };
    const double values[] = {3.5625, 3.5625, 0, 0.026067813920030342, 0,
                             0.0625, 0, 0, 0, 0, 0, 0};
    dimension = kind == 7 ? 1 : kind == 6 || kind == 10 ? 3 : 2;
    third_term = kind == 10;
    double x[] = {1, 0.5, 0.4}, lo[] = {-1, -2, 0.4}, hi[] = {2, 1, 0.4};
    double dx[] = {0.5, 0.25, 0.2};
    if (kind == 5) lo[0] = 0.5;
    if (kind == 8) dx[1] = -0.25;
    if (kind == 10) { lo[2] = -1; hi[2] = 1; }
    if (kind == 11) { lo[0] = -HUGE_VAL; hi[0] = HUGE_VAL; }
    nlopt_opt opt = nlopt_create(NLOPT_LN_BOBYQA, dimension);
    assert(opt);
    assert(nlopt_set_lower_bounds(opt, lo) > 0);
    assert(nlopt_set_upper_bounds(opt, hi) > 0);
    assert(nlopt_set_initial_step(opt, dx) > 0);
    assert(nlopt_set_min_objective(opt, objective, NULL) > 0);
    assert(nlopt_set_maxeval(opt, kind == 0 ? 1 : kind == 1 ? 2 : 500) > 0);
    if (kind == 2 || kind >= 5) assert(nlopt_set_xtol_abs1(opt, 1e-5) > 0);
    if (kind == 3) assert(nlopt_set_stopval(opt, 0.1) > 0);
    if (kind == 4) assert(nlopt_set_ftol_abs(opt, 0.1) > 0);
    if (kind == 9) {
        double tol[] = {1e-3, 1e-5};
        assert(nlopt_set_xtol_abs(opt, tol) > 0);
    }
    double value = 0;
    samples = 0;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    assert(result == results[kind] && samples == calls[kind]);
    assert(fabs(x[0] - points[kind][0]) < 1e-9);
    if (dimension > 1) assert(fabs(x[1] - points[kind][1]) < 1e-9);
    if (kind == 6) assert(x[2] == 0.4);
    if (kind == 10) assert(fabs(x[2] - 0.1) < 1e-9);
    assert(fabs(value - values[kind]) < 1e-10);
    nlopt_destroy(opt);
}

int main(void)
{
    for (int kind = 0; kind < 12; ++kind) check(kind);
    return 0;
}
