#include <assert.h>
#include <math.h>
#include "slsqp.c"

int main(void)
{
    {
        int n = 2, m = 0, meq = 0, nl = 4, la = 1, mode, indices[16];
        double l[] = {2, 0.5, 1, 0}, grad[] = {-4, -2}, a[] = {0, 0}, b[] = {0};
        double lo[] = {-INFINITY, -INFINITY}, hi[] = {1.5, INFINITY};
        double x[2], y[4], work[256];
        lsq_(&m, &meq, &n, &nl, &la, l, grad, a, b, lo, hi, x, y, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1.5) < 1e-12 && fabs(x[1] - 1.0 / 3) < 1e-12);
        assert(fabs(y[2] - 2.0 / 3) < 1e-12);
    }
    {
        int n = 2, m = 1, meq = 1, nl = 4, la = 1, mode, indices[16];
        double l[] = {1, 0, 1, 0}, grad[] = {-2, 0}, a[] = {1, 1}, b[] = {-1};
        double lo[] = {-INFINITY, -INFINITY}, hi[] = {INFINITY, INFINITY};
        double x[2], y[5], work[256];
        lsq_(&m, &meq, &n, &nl, &la, l, grad, a, b, lo, hi, x, y, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1.5) < 1e-12 && fabs(x[1] + 0.5) < 1e-12);
        assert(fabs(y[0] + 0.5) < 1e-12);
    }
    {
        int n = 2, m = 1, meq = 1, nl = 2, la = 1, mode, indices[16];
        double l[] = {1, 2}, grad[] = {-2, 0}, a[] = {1, 1}, b[] = {-1};
        double lo[] = {-INFINITY, 0}, hi[] = {INFINITY, 1};
        double x[2], y[5], work[256];
        lsq_(&m, &meq, &n, &nl, &la, l, grad, a, b, lo, hi, x, y, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1) < 1e-12 && fabs(x[1]) < 1e-12);
        assert(fabs(y[0] + 1) < 1e-12 && y[1] == 0 && y[2] == 0);
    }
    {
        int n = 1, m = 1, meq = 0, nl = 2, la = 1, mode, indices[16];
        double l[] = {1, 0}, grad[] = {-2}, a[] = {-1}, b[] = {1};
        double lo[] = {-INFINITY}, hi[] = {INFINITY}, x[1], y[3], work[256];
        lsq_(&m, &meq, &n, &nl, &la, l, grad, a, b, lo, hi, x, y, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1) < 1e-12 && fabs(y[0] - 1) < 1e-12);
        assert(y[1] == 0 && y[2] == 0);
    }
    {
        int n = 1, m = 2, meq = 0, nl = 2, la = 2, mode, indices[16];
        double l[] = {1, 0}, grad[] = {0}, a[] = {1, -1}, b[] = {-1, 0};
        double lo[] = {-INFINITY}, hi[] = {INFINITY}, x[1], y[4], work[256];
        lsq_(&m, &meq, &n, &nl, &la, l, grad, a, b, lo, hi, x, y, work, indices, &mode);
        assert(mode == 4);
    }
    return 0;
}
