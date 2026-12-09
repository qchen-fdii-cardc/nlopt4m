#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct trace {
    int calls;
    double x[128][2];
    int gradient[128];
};

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    struct trace *trace = data;
    assert(n == 2 && trace->calls < 128);
    int i = trace->calls++;
    trace->x[i][0] = x[0];
    trace->x[i][1] = x[1];
    trace->gradient[i] = gradient != NULL;
    if (gradient) {
        gradient[0] = 2 * (x[0] - 0.2);
        gradient[1] = 2 * (x[1] - 0.7);
    }
    return (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7);
}

int main(void)
{
    const double first[2][6][2] = {
        {{0,1}, {0.27735009811261457,0.58397485283107808}, {0.2,0.7},
         {0,0.4}, {0.11094003924504586,0.56641005886756879}, {0.2,0.7}},
        {{0,1}, {0.27735009811261457,0.58397485283107808}, {0.2,0.7},
         {-0.88383277566360108,1.7323522915498704},
         {-0.84177475996015583,1.6922919705627071},
         {-0.75765872855326544,1.6121713285883803}}
    };
    const double later[2][9][2] = {
        {{0,1.6}, {-0.41273416448619105,0.92977531168232164},
         {0.2,0.7}, {0.35857864376269044,0.54142135623730958},
         {0.2,0.7}, {0.71055728090000847,0.95527864045000421},
         {0.18935877251354344,0.70456052606562425},
         {-0.377211877297016,1.442129556524735},
         {-0.51265211443365477,0.91379563433009636}},
        {{-0.58942666573948455,1.4519300446397267},
         {-0.25913235547660768,0.4993740256523998},
         {-0.25091976230527502,1.9014286128198323}, {0.2,0.7},
         {0.18677673557231309,0.457586548121245},
         {0.29473405910055334,0.65875934358779487},
         {0.030902821773361924,1.8685166936274802},
         {0.6011150117432088,1.416145155592091},
         {-0.27021374249548552,0.90152017535520801}}
    };
    for (int algorithm = 0; algorithm < 2; ++algorithm) {
        int budgets[] = {1, 2, 5, 20, 50};
        for (int b = 0; b < 5; ++b) {
            double x[] = {0.8, 1.8}, lower[] = {-1, 0}, upper[] = {1, 2}, value;
            struct trace trace = {0};
            nlopt_srand(42);
            nlopt_opt opt = nlopt_create(algorithm ? NLOPT_GD_STOGO_RAND : NLOPT_GD_STOGO, 2);
            assert(opt);
            assert(nlopt_set_lower_bounds(opt, lower) > 0);
            assert(nlopt_set_upper_bounds(opt, upper) > 0);
            assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
            assert(nlopt_set_maxeval(opt, budgets[b]) > 0);
            assert(nlopt_optimize(opt, x, &value) == NLOPT_SUCCESS);
            if (budgets[b] == 50)
                for (int i = 0; i < 9; ++i)
                    for (int j = 0; j < 2; ++j)
                        assert(fabs(trace.x[6 + i * 5][j] - later[algorithm][i][j]) < 1e-12);
            assert(trace.calls == budgets[b] && nlopt_get_numevals(opt) == trace.calls);
            for (int i = 0; i < trace.calls && i < 6; ++i) {
                assert(trace.gradient[i]);
                assert(fabs(trace.x[i][0] - first[algorithm][i][0]) < 1e-12);
                assert(fabs(trace.x[i][1] - first[algorithm][i][1]) < 1e-12);
            }
            int best = b == 0 ? 0 : b == 1 ? 1 : 2;
            assert(fabs(x[0] - first[algorithm][best][0]) < 1e-12);
            assert(fabs(x[1] - first[algorithm][best][1]) < 1e-12);
            assert(fabs(value - ((x[0] - 0.2) * (x[0] - 0.2) +
                                  (x[1] - 0.7) * (x[1] - 0.7))) < 1e-12);
            nlopt_destroy(opt);
        }
    }
}
