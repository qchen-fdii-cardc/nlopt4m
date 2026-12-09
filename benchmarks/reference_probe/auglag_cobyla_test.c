#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct observations {
    int calls;
    double points[256][2];
};

static double objective(unsigned n, const double *x, double *g, void *data)
{
    struct observations *observations = data;
    assert(n == 2 && !g && observations->calls < 256);
    observations->points[observations->calls][0] = x[0];
    observations->points[observations->calls++][1] = x[1];
    return (x[0] - 1) * (x[0] - 1) + (x[1] - 0.25) * (x[1] - 0.25);
}

static double equality(unsigned n, const double *x, double *g, void *data)
{
    (void)data;
    assert(n == 2 && !g);
    return x[1] - 0.25;
}

static double inequality(unsigned n, const double *x, double *g, void *data)
{
    (void)data;
    assert(n == 2 && !g);
    return 0.4 - x[0];
}

int main(void)
{
    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    assert(major == 2 && minor == 11 && patch == 0);
    const int counts[2][2] = {{2, 81}, {50, 81}};
    const double best[2][2][2] = {
        {{0.8, 1.8}, {1.0135896300063565, 0.48761166866611239}},
        {{0.97707189490476032, 0.40239952855663047},
         {1.0042233028448844, 0.24903436711649307}}
    };
    for (int constrained = 0; constrained < 2; ++constrained)
        for (int b = 0; b < 2; ++b) {
            double x[] = {0.8, 1.8}, lower[] = {-2, -2}, upper[] = {2, 2}, value;
            struct observations observations = {0};
            nlopt_opt global = nlopt_create(NLOPT_AUGLAG, 2);
            nlopt_opt local = nlopt_create(NLOPT_LN_COBYLA, 2);
            assert(global && local);
            assert(nlopt_set_lower_bounds(global, lower) > 0);
            assert(nlopt_set_upper_bounds(global, upper) > 0);
            assert(nlopt_set_min_objective(global, objective, &observations) > 0);
            if (constrained) {
                assert(nlopt_add_equality_constraint(global, equality, NULL, 1e-8) > 0);
                assert(nlopt_add_inequality_constraint(global, inequality, NULL, 1e-8) > 0);
            }
            assert(nlopt_set_xtol_rel(local, 0.05) > 0);
            assert(nlopt_set_local_optimizer(global, local) > 0);
            assert(nlopt_set_maxeval(global, b ? 80 : 1) > 0);
            assert(nlopt_optimize(global, x, &value) == NLOPT_MAXEVAL_REACHED);
            assert(observations.calls == counts[constrained][b]);
            assert(nlopt_get_numevals(global) == observations.calls);
            for (int i = 0; i < 2; ++i)
                assert(fabs(x[i] - best[constrained][b][i]) < 1e-10);
            assert(fabs(value - ((x[0] - 1) * (x[0] - 1) +
                                 (x[1] - 0.25) * (x[1] - 0.25))) < 1e-12);
            if (constrained) {
                assert(fabs(observations.points[5][0] - -0.7179390273349141) < 1e-10);
                assert(fabs(observations.points[5][1] - 1.6835899686589306) < 1e-10);
            }
            nlopt_destroy(local);
            nlopt_destroy(global);
        }
}
