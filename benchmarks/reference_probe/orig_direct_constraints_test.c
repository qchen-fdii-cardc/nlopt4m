#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct state { int objective_calls, first_calls, second_calls; };

static double objective(unsigned n, const double *x, double *grad, void *data)
{
    struct state *s = data;
    assert(n == 2 && !grad);
    ++s->objective_calls;
    return (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7) - 2;
}

static double first(unsigned n, const double *x, double *grad, void *data)
{
    struct state *s = data;
    assert(n == 2 && !grad);
    ++s->first_calls;
    return 0.5 - x[0];
}

static double second(unsigned n, const double *x, double *grad, void *data)
{
    struct state *s = data;
    assert(n == 2 && !grad);
    ++s->second_calls;
    return x[1] - 1.0;
}

int main(void)
{
    const int evals[2][4] = {{7, 23, 75, 131}, {7, 23, 51, 111}};
    const int second_calls[2][4] = {{3, 7, 26, 41}, {3, 11, 27, 57}};
    const double xs[2][4] = {
        {0.66666666666666652, 0.66666666666666652, 0.51851851851851816, 0.51028806584362107},
        {0.66666666666666652, 0.59259259259259256, 0.55967078189300401, 0.51028806584362107}
    };
    const double ys[2][4] = {
        {1, 0.77777777777777779, 0.77777777777777779, 0.70370370370370372},
        {1, 0.77777777777777779, 0.70370370370370372, 0.70370370370370372}
    };
    for (int alg = 0; alg < 2; ++alg) {
        int budgets[] = {1, 20, 50, 100};
        for (int b = 0; b < 4; ++b) {
            double x[] = {0.0, 1.0}, lo[] = {-1, 0}, hi[] = {1, 2}, value;
            struct state s = {0};
            nlopt_opt opt = nlopt_create(alg ? NLOPT_GN_ORIG_DIRECT_L : NLOPT_GN_ORIG_DIRECT, 2);
            assert(opt);
            assert(nlopt_set_lower_bounds(opt, lo) > 0);
            assert(nlopt_set_upper_bounds(opt, hi) > 0);
            assert(nlopt_set_min_objective(opt, objective, &s) > 0);
            assert(nlopt_add_inequality_constraint(opt, first, &s, 0.5) > 0);
            assert(nlopt_add_inequality_constraint(opt, second, &s, 0.5) > 0);
            assert(nlopt_set_maxeval(opt, budgets[b]) > 0);
            assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
            assert(s.objective_calls == evals[alg][b]);
            assert(s.first_calls == evals[alg][b] && s.second_calls == second_calls[alg][b]);
            assert(fabs(x[0] - xs[alg][b]) < 1e-12 && fabs(x[1] - ys[alg][b]) < 1e-12);
            assert(fabs(value - ((x[0] - 0.2) * (x[0] - 0.2) +
                                  (x[1] - 0.7) * (x[1] - 0.7) - 2)) < 1e-12);
            nlopt_destroy(opt);
        }
    }
}
