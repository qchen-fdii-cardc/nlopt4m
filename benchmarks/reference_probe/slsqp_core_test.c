#include <assert.h>
#include <math.h>
#include "slsqp.c"

int main(void)
{
    int n = 2, m = 0, meq = 0, la = 1, iter = 0, mode = 0;
    int lw, ljw;
    double x[] = {4, -3}, lo[] = {-INFINITY, -INFINITY}, hi[] = {INFINITY, INFINITY};
    double c[1] = {0}, a[3] = {0}, grad[3], f, acc = 1e-8;
    double work[256] = {0};
    int indices[32] = {0};
    slsqpb_state state = {0};
    length_work(&lw, &ljw, m, meq, n);
    assert(lw <= 256 && ljw <= 32);
    const int modes[] = {-2, 1, -1, 0}, iterations[] = {1, 1, 1, 2};
    const double points[][2] = {{-2, 7}, {1, 2}, {1, 2}, {1, 2}};
    for (int i = 0; i < 10; ++i) {
        f = (x[0] - 1) * (x[0] - 1) + (x[1] - 2) * (x[1] - 2);
        grad[0] = 2 * (x[0] - 1);
        grad[1] = 2 * (x[1] - 2);
        grad[2] = 0;
        slsqp(&m, &meq, &la, &n, x, lo, hi, &f, c, grad, a,
              &acc, &iter, &mode, work, &lw, indices, &ljw, &state);
        assert(i < 4 && mode == modes[i] && iter == iterations[i]);
        assert(fabs(x[0] - points[i][0]) < 1e-12 && fabs(x[1] - points[i][1]) < 1e-12);
        if (mode == 0) break;
    }
    for (int kind = 0; kind < 3; ++kind) {
        int n1 = 1, m1 = 1, eq1 = kind == 1 ? 0 : 1, la1 = 1;
        int it1 = kind == 2 ? 1 : 0, mode1 = 0;
        int lw1, ljw1, indexes1[32] = {0};
        double p[] = {0}, lower[] = {-INFINITY}, upper[] = {INFINITY};
        double cv[1], jac[2], derivative[2], objective, accuracy = 1e-8, w1[256] = {0};
        slsqpb_state state1 = {0};
        length_work(&lw1, &ljw1, m1, eq1, n1);
        for (int k = 0; k < 15; ++k) {
            if (kind != 1) {
                objective = (p[0] - 2) * (p[0] - 2);
                derivative[0] = 2 * (p[0] - 2);
                cv[0] = p[0] - 1;
                jac[0] = 1;
            } else {
                objective = p[0] * p[0];
                derivative[0] = 2 * p[0];
                cv[0] = p[0] * p[0] - 1;
                jac[0] = 2 * p[0];
            }
            derivative[1] = jac[1] = 0;
            slsqp(&m1, &eq1, &la1, &n1, p, lower, upper, &objective, cv,
                  derivative, jac, &accuracy, &it1, &mode1, w1, &lw1, indexes1, &ljw1, &state1);
            if (kind == 1) {
                assert(k == 0 && mode1 == 0 && it1 == 5 && p[0] == 0);
            } else {
                const int expected[] = {-2, -1, kind == 2 ? 9 : 0};
                assert(k < 3 && mode1 == expected[k] && fabs(p[0] - 1) < 1e-12);
                assert(it1 == (k == 2 ? 2 : 1));
            }
            if (mode1 != -2 && mode1 != -1 && mode1 != 1) break;
        }
    }
    {
        int n1 = 1, m1 = 0, eq1 = 0, la1 = 1, it1 = 0, mode1 = 0;
        int lw1, ljw1, indexes1[32] = {0};
        double p[] = {0}, lower[] = {-1}, upper[] = {1};
        double cv[1] = {0}, jac[2] = {0}, derivative[2] = {0}, objective = 0;
        double accuracy = 0, w1[256] = {0};
        slsqpb_state state1 = {0};
        length_work(&lw1, &ljw1, m1, eq1, n1);
        slsqp(&m1, &eq1, &la1, &n1, p, lower, upper, &objective, cv,
              derivative, jac, &accuracy, &it1, &mode1, w1, &lw1, indexes1, &ljw1, &state1);
        assert(mode1 == 8 && it1 == 5 && p[0] == 0);
    }
    return 0;
}
