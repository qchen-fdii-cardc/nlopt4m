#include <assert.h>
#include <math.h>
#include "slsqp.c"

int main(void)
{
    {
        int n = 2, mc = 1, me = 2, mg = 1, lc = 1, le = 2, lg = 1;
        int mode, indices[8];
        double c[] = {1, 1}, d[] = {1}, e[] = {1, 0, 0, 1}, f[] = {2, 0};
        double g[] = {1, 0}, h[] = {0}, x[2], norm = -123, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1.5) < 1e-12 && fabs(x[1] + 0.5) < 1e-12);
        assert(fabs(norm - 1) < 1e-12);
        assert(fabs(work[0] + 0.5) < 1e-12 && work[1] == 0);
    }
    {
        int n = 2, mc = 1, me = 2, mg = 0, lc = 1, le = 2, lg = 1;
        int mode, indices[8];
        double c[] = {1, 1}, d[] = {1}, e[] = {1, 0, 0, 1}, f[] = {2, 0};
        double g[] = {0, 0}, h[] = {0}, x[2], norm = -123, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1.5) < 1e-12 && fabs(x[1] + 0.5) < 1e-12);
        assert(fabs(norm - sqrt(0.5)) < 1e-12 && fabs(work[0] + 0.5) < 1e-12);
    }
    {
        int n = 2, mc = 1, me = 2, mg = 1, lc = 1, le = 2, lg = 1;
        int mode, indices[8];
        double c[] = {1, 1}, d[] = {1}, e[] = {1, 0, 0, 1}, f[] = {2, 0};
        double g[] = {-1, 0}, h[] = {-1}, x[2], norm, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 1 && fabs(x[0] - 1) < 1e-12 && fabs(x[1]) < 1e-12);
        assert(fabs(norm - sqrt(1.5)) < 1e-12);
        assert(fabs(work[0]) < 1e-12 && fabs(work[1] - 1) < 1e-12);
    }
    {
        int n = 2, mc = 2, me = 2, mg = 1, lc = 2, le = 2, lg = 1;
        int mode, indices[8];
        double c[] = {1, 0, 0, 1}, d[] = {1, 2}, e[] = {1, 0, 0, 1}, f[] = {2, 0};
        double g[] = {-1, 0}, h[] = {0}, x[2], norm = -123, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 1 && x[0] == 1 && x[1] == 2 && norm == -123);
        assert(work[0] == -1 && work[1] == 2 && work[2] == 0);
    }
    {
        int n = 1, mc = 1, me = 1, mg = 0, lc = 1, le = 1, lg = 1;
        int mode, indices[8];
        double c[] = {0}, d[] = {1}, e[] = {1}, f[] = {0};
        double g[] = {0}, h[] = {0}, x[1], norm, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 6);
    }
    {
        int n = 1, mc = 0, me = 1, mg = 0, lc = 1, le = 1, lg = 1;
        int mode, indices[8];
        double c[] = {0}, d[] = {0}, e[] = {0}, f[] = {1};
        double g[] = {0}, h[] = {0}, x[1], norm, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 7);
    }
    {
        int n = 1, mc = 0, me = 1, mg = 1, lc = 1, le = 1, lg = 1;
        int mode, indices[8];
        double c[] = {0}, d[] = {0}, e[] = {0}, f[] = {1};
        double g[] = {1}, h[] = {0}, x[1], norm, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 5);
    }
    {
        int n = 1, mc = 0, me = 1, mg = 2, lc = 1, le = 1, lg = 2;
        int mode, indices[8];
        double c[] = {0}, d[] = {0}, e[] = {1}, f[] = {0};
        double g[] = {1, -1}, h[] = {1, 0}, x[1], norm, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 4);
    }
    {
        int n = 1, mc = 0, me = 1, mg = 1, lc = 1, le = 1, lg = 1;
        int mode, indices[8];
        double c[] = {0}, d[] = {0}, e[] = {1}, f[] = {2};
        double g[] = {1}, h[] = {1}, x[1], norm, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 1 && x[0] == 2 && norm == 0 && work[0] == 0);
    }
    {
        int n = 3, mc = 2, me = 3, mg = 1, lc = 2, le = 3, lg = 1;
        int mode, indices[8];
        double c[] = {1, 0, 1, 1, 0, 1}, d[] = {2, 2};
        double e[] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, f[] = {0, 0, 0};
        double g[] = {1, 0, 0}, h[] = {1}, x[3], norm, work[100];
        lsei_(c, d, e, f, g, h, &lc, &mc, &le, &me, &lg, &mg,
              &n, x, &norm, work, indices, &mode);
        assert(mode == 1);
        for (int i = 0; i < 3; ++i) assert(fabs(x[i] - 1) < 1e-12);
        assert(fabs(norm - sqrt(17.0 / 3)) < 1e-12);
        assert(fabs(work[0]) < 1e-12 && fabs(work[1] - 1) < 1e-12);
        assert(fabs(work[2] - 1) < 1e-12);
    }
    return 0;
}
