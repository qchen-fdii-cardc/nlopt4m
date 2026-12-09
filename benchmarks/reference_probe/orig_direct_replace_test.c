#include <assert.h>
#include <math.h>
#include <stdio.h>

extern void direct_dirreplaceinf_(int *, int *, double *, double *, double *,
    int *, int *, int *, double *, double *, int *, const int *, int *,
    int *, FILE *, double *, int);

int main(void)
{
    int n = 2, maxfunc = 8, maxdeep = 12, maxdim = 2, freepos = 6, oldfree = 0;
    int depth[16] = {0,0, 1,1, 1,0, 0,1, 1,1};
    int anchor[14] = {0,1,2}, point[8] = {3,5,4,0,0};
    double centers[16] = {0.5,0.5, 0.8,0.5, 0.1,0.5, 0.5,0.9, 0.9,0.1};
    double values[16] = {INFINITY,1, 1,0, INFINITY,2, INFINITY,2, 2,0};
    double thirds[13] = {1, 1.0/3.0, 1.0/9.0, 1.0/27.0};
    double c1[] = {2,2}, c2[] = {-0.5,0}, fmax = 2;
    direct_dirreplaceinf_(&freepos, &oldfree, values, centers, thirds, depth,
        anchor, point, c1, c2, &maxfunc, &maxdeep, &maxdim, &n, NULL, &fmax, 1);
    double expected = 1.0 + (double) 1e-6f;
    assert(values[0] == expected && values[1] == 1);
    assert(isinf(values[4]) && values[5] == 2);
    assert(values[6] == expected && values[7] == 1);
    assert(anchor[1] == 1 && point[0] == 4 && point[3] == 3 && point[2] == 0);
    assert(anchor[2] == 2 && point[1] == 5 && point[4] == 0);

    n = 1; maxdim = 1; freepos = 5;
    int depth1[] = {1, 1, 1, 1, 0, 0, 0, 0};
    int anchor1[] = {0, 0, 2, 0};
    int point1[] = {4, 3, 1, 0, 0, 0, 0, 0};
    double centers1[] = {0.5, 0.1, 0.5 + 1.0/3.0, 0.9, 0, 0, 0, 0};
    double values1[] = {INFINITY,2, -3,0, -2,0, INFINITY,2, 0,0, 0,0, 0,0, 0,0};
    direct_dirreplaceinf_(&freepos, &oldfree, values1, centers1, thirds, depth1,
        anchor1, point1, c1, c2, &maxfunc, &maxdeep, &maxdim, &n, NULL, &fmax, 1);
    expected = -2.0 + 2.0 * (double) 1e-6f;
    assert(values1[0] == expected && values1[1] == 1);
    assert(values1[6] == expected && values1[7] == 1);
    assert(anchor1[2] == 2 && point1[1] == 3 && point1[2] == 1);
    assert(point1[0] == 4 && point1[3] == 0);
    return 0;
}
