/* Compile against the pinned NLopt source and build, not a system NLopt. */
#include <assert.h>
#include <float.h>
#include <math.h>

#include "praxis.c"

struct trace {
    int calls;
    double points[8][2];
};

static double objective(int n, const double *x, void *data)
{
    struct trace *trace = data;
    assert(n == 2 && trace->calls < 8);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    return (x[0] - 0.5) * (x[0] - 0.5) +
           (x[1] - 0.8) * (x[1] - 0.8);
}

static void check(int lines, double previous_distance)
{
    double x[] = {1.0, 0.5}, q0[] = {-1.0, 0.2}, q1[] = {0.0, 1.0};
    double work[2], best[2], tolerance = 1e-8, max_step = 1.0;
    int evaluations = 0;
    struct trace trace = {0};
    nlopt_stopping stop = {.n = 2, .minf_max = -HUGE_VAL, .nevals_p = &evaluations};
    struct global_s global = {.fx = 0.34, .ldt = 1.0, .dmin__ = 1.0, .nl = lines};
    struct q_s q = {.q0 = q0, .q1 = q1, .t_flin = work, .qd0 = previous_distance,
                    .qf1 = 0.29, .fbest = HUGE_VAL, .xbest = best, .stop = &stop};
    quad_(2, objective, &trace, x, &tolerance, DBL_EPSILON, &max_step, &global, &q);
    assert(q0[0] == 0 && q0[1] == 1 && q1[0] == 1 && q1[1] == 0.5);
    assert(fabs(q.qd0 - 1.1180339887498949) < 1e-15 && q.qf1 == 0.34);
    if (lines < 12 || previous_distance == 0.0) {
        assert(trace.calls == 0 && global.nl == lines);
        assert(x[0] == 1 && x[1] == 0.5 && global.fx == 0.34);
    } else {
        const double expected[][2] = {
            {-1.1246117974981074, 0.027864045000420563},
            {0.49886773188115885, 0.94215761625717154}
        };
        assert(trace.calls == 2 && evaluations == 2 && global.nl == 13);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                assert(fabs(trace.points[i][j] - expected[i][j]) < 1e-14);
        assert(fabs(global.fx - 0.020210069891014173) < 1e-14);
        assert(fabs(x[0] - expected[1][0]) < 1e-14);
        assert(fabs(x[1] - expected[1][1]) < 1e-14);
    }
}

int main(void)
{
    check(11, 1.0);
    check(12, 0.0);
    check(12, 1.0);
    return 0;
}
