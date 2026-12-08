#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct trace {
    int calls;
    double points[200][3];
};

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    struct trace *trace = data;
    assert(n == 3 && gradient == NULL && trace->calls < 200);
    for (unsigned i = 0; i < n; ++i) trace->points[trace->calls][i] = x[i];
    ++trace->calls;
    double a = x[0] + x[1] - 1, b = x[0] - x[1] - 2, c = x[2] - 0.3;
    return a * a + 10 * b * b + 0.5 * c * c;
}

int main(void)
{
    struct trace trace = {0};
    nlopt_opt opt = nlopt_create(NLOPT_LN_PRAXIS, 3);
    assert(opt);
    assert(nlopt_set_min_objective(opt, objective, &trace) > 0);
    assert(nlopt_set_initial_step1(opt, 1) > 0);
    assert(nlopt_set_maxeval(opt, 80) > 0);
    nlopt_srand(42);
    double x[] = {1, 1, 1}, value;
    nlopt_result result = nlopt_optimize(opt, x, &value);
    const double expected[][3] = {
        {1, 1, 1}, {1.0002114319833457, 1, 1}, {1.0004228639666917, 1, 1},
        {2, 1, 1}, {2, 1.0002990099783671, 1}, {2, 0.99970099002163293, 1},
        {2, 0, 1}, {2, 0, 1.0002729575167846}, {2, 0, 0.99972704248321531},
        {2, 0, 0.30000000208612865}, {2.0001774702040729, 0, 0.30000000208612865},
        {1.9090909090907304, 0, 0.30000000208612865},
        {1.8181818181814609, -1, -0.39999999582774248},
        {1.9257300595083122, 0.18303065459303935, 0.42812145991943074},
        {1.9090909090907304, 0, 0.30024970274127238},
        {1.9090909090907304, 0, 0.29999999999977517},
        {1.8896367589254854, -0.045071441244532072, 0.29684689469211073},
        {1.8896367589254854, -0.045071441244532072, 0.29708655154546931},
        {1.8896367589254854, -0.045071441244532072, 0.29999997465614403},
        {1.889826333195108, -0.045071441244532072, 0.29999997465614403}
    };
    assert(result == NLOPT_MAXEVAL_REACHED && trace.calls == 80);
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 3; ++j)
            assert(fabs(trace.points[i][j] - expected[i][j]) < 1e-10);
    assert(fabs(x[0] - 1.5) < 1e-10 && fabs(x[1] + 0.5) < 1e-10);
    assert(fabs(x[2] - 0.3) < 1e-10 && value < 1e-20);
    nlopt_destroy(opt);
    return 0;
}
