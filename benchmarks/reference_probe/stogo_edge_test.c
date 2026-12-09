#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct state { int which, calls; double points[256][2]; };
static double function(unsigned n, const double *x, double *g, void *data)
{
    struct state *s = data;
    assert(n == 2 && g && s->calls < 256);
    s->points[s->calls][0] = x[0];
    s->points[s->calls++][1] = x[1];
    if (s->which == 0) { g[0] = g[1] = 0; return 1; }
    if (s->which == 1) {
        g[0] = 2 * (x[0] - 2); g[1] = 2 * x[1];
        return (x[0]-2)*(x[0]-2) + x[1]*x[1];
    }
    g[0] = 4*x[0]*(x[0]*x[0]-0.36);
    g[1] = 2*(x[1]-0.1);
    return (x[0]*x[0]-0.36)*(x[0]*x[0]-0.36) + (x[1]-0.1)*(x[1]-0.1);
}

int main(void)
{
    const double best[3][2][2] = {
        {{0,0},{0,0}},
        {{0.9,0},{0.98252857967312401,-0.18847279554664773}},
        {{-0.6,0.1},{-0.6000000868133637,0.10000047397018329}}
    };
    const double checks[3][2][3][2] = {
        {{{0.8,0.5},{0.9,0.1405},{0.2,0.76}},
         {{0.36754407655354476,0.61430869134361821},{-0.4613466294339989,-0.11872422042289421},{-0.61783551372517698,-0.25876583899662409}}},
        {{{-0.7,0},{-0.8,-0.5},{0.79736837020479034,0.16035088397269462}},
         {{-0.55207155997448321,-0.57340252966367777},{-0.5,-0.5},{0.38284014324305327,0.3128507204531969}}},
        {{{-0.58348001902204805,0.10338774799577485},{-0.65,0},{-0.25980660057837734,0.28712647759321025}},
         {{-0.25091976230527502,0.90142861281983233},{-0.590898579801727,0.096473185473343492},{-0.094727407226488702,-0.11969501252079739}}}
    };
    const int indices[] = {24,54,99};
    for (int which = 0; which < 3; ++which)
        for (int alg = 0; alg < 2; ++alg) {
            double x[] = {0.0, 0.0}, lo[] = {-1.0, -1.0}, hi[] = {1.0, 1.0}, value;
            struct state s = {which, 0, {{0}}};
            nlopt_srand(42);
            nlopt_opt opt = nlopt_create(alg ? NLOPT_GD_STOGO_RAND : NLOPT_GD_STOGO, 2);
            assert(opt && nlopt_set_lower_bounds(opt, lo) > 0 && nlopt_set_upper_bounds(opt, hi) > 0);
            assert(nlopt_set_min_objective(opt, function, &s) > 0 && nlopt_set_maxeval(opt, 100) > 0);
            assert(nlopt_optimize(opt, x, &value) == NLOPT_SUCCESS);
            assert(s.calls == 100 && nlopt_get_numevals(opt) == 100);
            for (int j = 0; j < 2; ++j)
                assert(fabs(x[j] - best[which][alg][j]) < 1e-11);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 2; ++j)
                    assert(fabs(s.points[indices[i]][j] - checks[which][alg][i][j]) < 1e-11);
            nlopt_destroy(opt);
        }
}
