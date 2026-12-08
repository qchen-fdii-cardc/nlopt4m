#include <assert.h>
#include <math.h>
#include "slsqp.c"

int main(void)
{
    {
        int n = 2, me = 3, mg = 2, le = 3, lg = 2, mode, indices[2];
        double e[] = {1, 0, 1, 0, 2, 1}, f[] = {2, 0, 1};
        double g[] = {1, 1, 1, 0}, h[] = {3, 0}, x[2], norm;
        double work[(2 + 1) * (2 + 2) + 2 * 2];
        lsi_(e, f, g, h, &le, &me, &lg, &mg, &n, x, &norm, work, indices, &mode);
        assert(mode == 1);
        assert(fabs(x[0] - 2.8) < 1e-12 && fabs(x[1] - 0.2) < 1e-12);
        assert(fabs(norm - sqrt(4.8)) < 1e-12);
        assert(fabs(work[0] - 2.8) < 1e-12 && work[1] == 0);
    }
    {
        int n = 1, me = 2, mg = 1, le = 2, lg = 1, mode, indices[1];
        double e[] = {0, 0}, f[] = {1, 1}, g[] = {1}, h[] = {0}, x[1], norm;
        double work[(1 + 1) * (1 + 2) + 2 * 1];
        lsi_(e, f, g, h, &le, &me, &lg, &mg, &n, x, &norm, work, indices, &mode);
        assert(mode == 5);
    }
    {
        int n = 1, me = 1, mg = 2, le = 1, lg = 2, mode, indices[2];
        double e[] = {1}, f[] = {0}, g[] = {1, -1}, h[] = {1, 0}, x[1], norm;
        double work[(1 + 1) * (2 + 2) + 2 * 2];
        lsi_(e, f, g, h, &le, &me, &lg, &mg, &n, x, &norm, work, indices, &mode);
        assert(mode == 4);
    }
    {
        int n = 2, me = 2, mg = 0, le = 2, lg = 1, mode, indices[1];
        double e[] = {2, 0, 1, 3}, f[] = {5, 6}, g[2] = {0, 0}, h[1] = {0};
        double x[2], norm, work[(2 + 1) * (0 + 2)];
        lsi_(e, f, g, h, &le, &me, &lg, &mg, &n, x, &norm, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1.5) < 1e-12);
        assert(fabs(x[1] - 2) < 1e-12 && norm == 0);
    }
    return 0;
}
