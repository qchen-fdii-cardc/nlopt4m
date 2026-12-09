#include <assert.h>
#include <math.h>
#include <stdio.h>

typedef double (*objective_fn)(int, const double *, int *, void *);
extern void direct_dirinitlist_(int *, int *, int *, double *, int *, const int *);
extern void direct_dirinit_(double *, objective_fn, double *, int *, int *, int *,
    int *, int *, FILE *, int *, int *, int *, double *, double *, double *,
    double *, double *, int *, double *, double *, int *, const int *, int *,
    int *, double *, int *, int *, int *, void *, int, double, double, int *);

struct calls { int n; int constrained; };

static double objective(int n, const double *x, int *undefined, void *data)
{
    struct calls *calls = data;
    assert(n == 2);
    ++calls->n;
    *undefined = calls->constrained == 2 ||
                 (calls->constrained == 1 && x[0] < 0.5);
    return (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7);
}

int main(void)
{
    for (int constrained = 0; constrained < 3; ++constrained) {
        int n = 2, maxfunc = 32, maxdeep = 40, maxor = 2;
        int point[32] = {0}, depth[64] = {0}, anchor[42] = {0};
        int axes[2] = {0}, list[4] = {0}, freepos, actdeep, maxi = 0;
        int best = 0, feasible = 0, any_infeasible = 0, error = 0, stop = 0;
        double values[64] = {0}, center[64] = {0}, work[2] = {0}, x[2] = {0};
        double scale[] = {2, 2}, offset[] = {-0.5, 0};
        double thirds[41] = {0}, levels[41] = {0}, minf = 0, maxf = 0;
        struct calls calls = {0, constrained};
        direct_dirinitlist_(anchor, &freepos, point, values, &maxfunc, &maxdeep);
        direct_dirinit_(values, objective, center, depth, &actdeep, point,
            anchor, &freepos, NULL, axes, &maxi, list, work, x, scale, offset,
            &minf, &best, thirds, levels, &maxfunc, &maxdeep, &n, &maxor,
            &maxf, &feasible, &any_infeasible, &error, &calls, 0, 0, 0, &stop);
        assert(calls.n == 5 && error == 0 && freepos == 6);
        assert(best == (constrained == 1 ? 2 : 1));
        assert(feasible == (constrained == 2));
        assert(any_infeasible == (constrained != 0));
        if (constrained == 2) {
            assert(isinf(minf) && isinf(maxf));
        } else {
            double expected = constrained ? 0.30777777777777765 : 0.13;
            assert(fabs(minf - expected) < 1e-12);
            assert(constrained ? isinf(maxf) : fabs(maxf - 0.97444444444444422) < 1e-12);
        }
        assert(depth[0] == 1 && depth[1] == 1);
        if (constrained == 1) {
            assert(values[1] == 1 && values[3] == 0 && values[5] == 2);
            assert(depth[2] == 1 && depth[3] == 0);
            assert(depth[6] == 1 && depth[7] == 1);
        } else if (constrained == 0) {
            assert(depth[2] == 1 && depth[3] == 1);
            assert(depth[6] == 0 && depth[7] == 1);
        } else {
            assert(values[1] == 1 && values[3] == 2 && values[5] == 2);
            assert(depth[2] == 1 && depth[3] == 0);
            assert(depth[6] == 1 && depth[7] == 1);
        }
    }
}
