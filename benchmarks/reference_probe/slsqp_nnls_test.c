#include <assert.h>
#include <math.h>
#include "slsqp.c"

static void run(int kind)
{
    int m = 3, n = 2, mda = 3, mode;
    double a[] = {1, 0, 1, 0, 1, 1};
    double b[] = {1, 2, 2}, x[2], norm, w[2], z[3];
    int indices[2];
    if (kind == 1) { b[1] = -2; b[2] = 0; }
    if (kind == 2) {
        a[0] = 1; a[1] = 0; a[2] = 0;
        a[3] = 2; a[4] = 0; a[5] = 0;
        b[0] = 1; b[1] = 1; b[2] = 0;
    }
    nnls_(a, &mda, &m, &n, b, x, &norm, w, z, indices, &mode);
    const double xs[][2] = {{0.66666666666666696, 1.6666666666666663},
                            {0.49999999999999978, 0}, {0, 0.5}};
    const double norms[] = {0.57735026918962595, 2.1213203435596424, 1};
    const double duals[][2] = {{0, 0}, {0, -2.5}, {0, 0}};
    const int orders[][2] = {{2, 1}, {1, 2}, {2, 1}};
    const double matrices[][6] = {
        {0.70710678118654746, -1.2247448713915889, 0, 1.4142135623730951, 0, 0},
        {-1.4142135623730951, 0, 0, -0.70710678118654746, 1, 0.70710678118654746},
        {-1, 0, 0, -2, 0, 0}
    };
    const double rhs[][3] = {
        {2.8284271247461898, -0.81649658092772626, -0.57735026918962595},
        {-0.70710678118654724, -2, -0.70710678118654746},
        {-1, 1, 0}
    };
    assert(mode == 1 && fabs(norm - norms[kind]) < 1e-12);
    for (int i = 0; i < n; ++i) {
        assert(fabs(x[i] - xs[kind][i]) < 1e-12);
        assert(fabs(w[i] - duals[kind][i]) < 1e-12);
        assert(indices[i] == orders[kind][i]);
    }
    for (int i = 0; i < 6; ++i) assert(fabs(a[i] - matrices[kind][i]) < 1e-12);
    for (int i = 0; i < 3; ++i) assert(fabs(b[i] - rhs[kind][i]) < 1e-12);
}

int main(void)
{
    run(0); run(1); run(2);
    {
        int m = 2, n = 3, mda = 2, mode;
        double a[] = {0, 0, 1, 0, 0, 1};
        double b[] = {3, 4}, x[3], norm, w[3], z[2];
        int indices[3];
        nnls_(a, &mda, &m, &n, b, x, &norm, w, z, indices, &mode);
        assert(mode == 1 && norm == 0);
        assert(x[0] == 0 && x[1] == 3 && x[2] == 4);
        assert(w[0] == 0 && w[1] == 0 && w[2] == 0);
        assert(indices[0] == 3 && indices[1] == 2 && indices[2] == 1);
    }
    {
        int m = 3, n = 3, mda = 3, mode;
        double a[] = {1, 0, 0, 0, 1, 0, 1, 1, 2};
        double b[] = {2, 1, -0.4}, x[3], norm, w[3], z[3];
        int indices[3];
        nnls_(a, &mda, &m, &n, b, x, &norm, w, z, indices, &mode);
        assert(mode == 1 && fabs(norm - 0.4) < 1e-12);
        assert(fabs(x[0] - 2) < 1e-12 && fabs(x[1] - 1) < 1e-12 && x[2] == 0);
        assert(fabs(w[2] + 0.8) < 1e-12);
        assert(indices[0] == 1 && indices[1] == 2 && indices[2] == 3);
    }
    return 0;
}
