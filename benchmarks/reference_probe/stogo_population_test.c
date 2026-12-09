#include <assert.h>
#include <nlopt.h>
#include <math.h>
struct trace { int calls; double first[2]; };
static double function(unsigned n, const double *x, double *g, void *data)
{
    struct trace *t = data;
    assert(n == 2 && g);
    if (t->calls++ == 0) { t->first[0] = x[0]; t->first[1] = x[1]; }
    g[0] = 2*x[0]; g[1] = 2*x[1];
    return x[0]*x[0] + x[1]*x[1];
}
int main(void)
{
    int populations[] = {1, 5, 7};
    double expected[][2] = {{0,0}, {0.20223002348641761,0.41614515559209098},
                            {0.66488528160084348,-0.57532177864344769}};
    for (int i = 0; i < 3; ++i) {
        double x[] = {0,0}, lo[] = {-1,-1}, hi[] = {1,1}, value;
        struct trace trace = {0};
        nlopt_srand(42);
        nlopt_opt opt = nlopt_create(NLOPT_GD_STOGO_RAND, 2);
        assert(opt && nlopt_set_lower_bounds(opt, lo) > 0 && nlopt_set_upper_bounds(opt, hi) > 0);
        assert(nlopt_set_min_objective(opt, function, &trace) > 0);
        assert(nlopt_set_population(opt, populations[i]) > 0 && nlopt_set_maxeval(opt, 1) > 0);
        assert(nlopt_optimize(opt, x, &value) == NLOPT_SUCCESS);
        assert(trace.calls == 1);
        assert(fabs(trace.first[0] - expected[i][0]) < 1e-12);
        assert(fabs(trace.first[1] - expected[i][1]) < 1e-12);
        nlopt_destroy(opt);
    }
}
