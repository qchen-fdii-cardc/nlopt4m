#include <assert.h>
#include <math.h>
#include <stdio.h>

extern int direct_dirgetlevel_(int *, int *, int *, int *, int);
extern void direct_dirget_i__(int *, int *, int *, int *, int *, int *);
extern void direct_dirsamplepoints_(double *, int *, double *, int *, int *,
    int *, FILE *, double *, int *, int *, int *, double *, double *, double *,
    int *, double *, int *, int *, const int *, int *);
extern void direct_dirdivide_(int *, int *, int *, int *, int *, int *, int *,
    double *, int *, double *, int *, const int *, int *);

int main(void)
{
    for (int scenario = 0; scenario < 3; ++scenario) {
        int tie = scenario != 0;
        int n = 3, maxfunc = 7, maxdeep = 100;
        int sample = 1, start = 0, freepos = 2, count = 0, oops = 0;
        int depth[21] = {1, 0, 0}, point[] = {0, 3, 4, 5, 6, 7, 0};
        int axes[3] = {0}, list[6] = {0};
        double center[21] = {0.5, 0.5, 0.5};
        double values[14] = {0}, work[3] = {0}, x[3] = {0}, bounds[3] = {0};
        double delta = 1.0/3.0, minf = 0;
        int minpos = 0;
        assert(direct_dirgetlevel_(&sample, depth, &maxfunc, &n, 0) == 1);
        assert(direct_dirgetlevel_(&sample, depth, &maxfunc, &n, 1) == 0);
        direct_dirget_i__(depth, &sample, axes, &count, &n, &maxfunc);
        assert(count == 2 && axes[0] == 2 && axes[1] == 3);
        direct_dirsamplepoints_(center, axes, &delta, &sample, &start, depth,
            NULL, values, &freepos, &count, point, x, bounds, &minf, &minpos,
            bounds, &n, &maxfunc, &maxdeep, &oops);
        assert(!oops && start == 2 && freepos == 6);
        assert(fabs(center[4] - (0.5 + delta)) < 1e-15);
        assert(fabs(center[7] - (0.5 - delta)) < 1e-15);
        assert(fabs(center[11] - (0.5 + delta)) < 1e-15);
        assert(fabs(center[14] - (0.5 - delta)) < 1e-15);
        values[2] = scenario == 2 ? INFINITY : tie ? 2 : 3;
        values[4] = scenario == 2 ? INFINITY : tie ? 1 : 2;
        values[6] = scenario == 2 ? INFINITY : 1;
        values[8] = scenario == 2 ? INFINITY : 4;
        int current = 0;
        direct_dirdivide_(&start, &current, depth, point, axes, &sample, list,
            work, &count, values, &maxfunc, &maxdeep, &n);
        const int expected[15] = {
            1, 1, 1,
            1, 1, tie ? 0 : 1,
            1, 1, tie ? 0 : 1,
            1, tie ? 1 : 0, 1,
            1, tie ? 1 : 0, 1
        };
        for (int i = 0; i < 15; ++i) assert(depth[i] == expected[i]);
    }
}
