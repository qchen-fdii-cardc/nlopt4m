#include <assert.h>
#include <stdio.h>
#include <string.h>

extern void direct_dirchoose_(int *, int *, int *, double *, double *, double,
    double, double *, int *, int *, int *, const int *, const int *, int *,
    FILE *, int *, double *, int *, int);
extern void direct_dirdoubleinsert_(int *, int *, int *, int *, double *,
    const int *, int *, const int *, int *);

int main(void)
{
    const int maxdeep = 4, maxdiv = 16;
    int n = 1, maxfunc = 5, actdeep = 2, maxpos = 0, cheat = 0, infeasible = 0;
    int anchor[] = {0, 1, 2, 3, 0, 0};
    int depths[] = {0, 1, 2, 1, 1};
    int point[] = {0, 4, 0, 5, 0};
    double f[] = {0.4, 0, 0.15, 0, 0.1, 0, 0.15, 0, 0.2, 0};
    double sizes[] = {1, 0.5, 0.25, 0.125, 0.0625};
    double minf = 0.1, kmax = 0.0;
    int selected[32] = {0};
    direct_dirchoose_(anchor, selected, &actdeep, f, &minf, 0, 0, sizes,
        &maxpos, depths, &maxfunc, &maxdeep, &maxdiv, &n, NULL, &cheat,
        &kmax, &infeasible, 1);
    assert(maxpos == 3);
    assert(selected[0] == 1 && selected[1] == 2 && selected[2] == 3);
    int error = 0;
    direct_dirdoubleinsert_(anchor, selected, &maxpos, point, f, &maxdeep,
        &maxfunc, &maxdiv, &error);
    assert(maxpos == 4 && !error && selected[3] == 4);
    memset(selected, 0, sizeof(selected));
    f[2] = 0.5;
    direct_dirchoose_(anchor, selected, &actdeep, f, &minf, 0, 0, sizes,
        &maxpos, depths, &maxfunc, &maxdeep, &maxdiv, &n, NULL, &cheat,
        &kmax, &infeasible, 1);
    assert(maxpos == 3 && selected[0] == 1 && selected[1] == 0 && selected[2] == 3);
    f[2] = 0.15;
    anchor[0] = 5;
    direct_dirchoose_(anchor, selected, &actdeep, f, &minf, 0, 0, sizes,
        &maxpos, depths, &maxfunc, &maxdeep, &maxdiv, &n, NULL, &cheat,
        &kmax, &infeasible, 1);
    assert(maxpos == 4 && selected[3] == 5 && selected[maxdiv + 3] == 1);
    direct_dirdoubleinsert_(anchor, selected, &maxpos, point, f, &maxdeep,
        &maxfunc, &maxdiv, &error);
    assert(maxpos == 6 && selected[4] == 4 && selected[5] == 4);
    infeasible = 1;
    direct_dirchoose_(anchor, selected, &actdeep, f, &minf, 0, 0, sizes,
        &maxpos, depths, &maxfunc, &maxdeep, &maxdiv, &n, NULL, &cheat,
        &kmax, &infeasible, 1);
    assert(maxpos == 1 && selected[0] == 1);
    return 0;
}
