#include <assert.h>
#include <math.h>
#include "slsqp.c"

int main(void)
{
    {
        int n = 2, m = 2, mg = 2, mode, indices[2];
        double g[] = {1, 1, 1, 0}, h[] = {2, 0};
        double x[2], norm, work[(2 + 2) * (2 + 1) + 2 * 2];
        ldp_(g, &mg, &m, &n, h, x, &norm, work, indices, &mode);
        assert(mode == 1);
        assert(fabs(x[0] - 1) < 1e-12 && fabs(x[1] - 1) < 1e-12);
        assert(fabs(norm - sqrt(2)) < 1e-12);
        assert(fabs(work[0] - 1) < 1e-12 && work[1] == 0);
    }
    {
        int n = 1, m = 2, mg = 2, mode, indices[2];
        double g[] = {1, -1}, h[] = {1, 0};
        double x[1], norm, work[(2 + 2) * (1 + 1) + 2 * 2];
        ldp_(g, &mg, &m, &n, h, x, &norm, work, indices, &mode);
        assert(mode == 4);
    }
    {
        int n = 1, m = 0, mg = 1, mode, indices[1];
        double g[1] = {0}, h[1] = {0}, x[1], norm, work[4];
        ldp_(g, &mg, &m, &n, h, x, &norm, work, indices, &mode);
        assert(mode == 1 && x[0] == 0 && norm == 0);
    }
    return 0;
}
