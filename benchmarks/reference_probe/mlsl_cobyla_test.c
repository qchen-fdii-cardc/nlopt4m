#include <assert.h>
#include <math.h>
#include <nlopt.h>

struct observations {
    int calls;
    double points[128][2];
};

static double quadratic(unsigned n, const double *x, double *g, void *data)
{
    struct observations *observations = data;
    assert(n == 2 && !g && observations->calls < 128);
    observations->points[observations->calls][0] = x[0];
    observations->points[observations->calls++][1] = x[1];
    return (x[0] - 0.2) * (x[0] - 0.2) +
           3 * (x[1] - 0.7) * (x[1] - 0.7);
}

int main(void)
{
    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    assert(major == 2 && minor == 11 && patch == 0);
    const int indices[] = {5, 10, 20, 50, 75};
    const double points[2][5][2] = {
        {
            {0.46398788362281018, 1.1973169683940732},
            {0.57303118658815322, 0.59266297742787977},
            {-0.68796271911512696, 0.31198904067240529},
            {0.12433543374861114, 0.58884914058694482},
            {0.36846605302431379, 0.88030498747920261}
        },
        {
            {0.6875, 0.4375}, {0.65784246651050238, 0.69487777275462748},
            {0.22350743513203805, 0.67348050090993083},
            {0.22329930007683887, 0.70588018113251194},
            {0.65625, 0.96875}
        }
    };
    const double best[2][2] = {
        {0.20166016135681838, 0.69696753160517033},
        {0.18488501115328598, 0.70454393995307785}
    };
    for (int sobol = 0; sobol < 2; ++sobol) {
        double x[] = {0.8, 1.8}, lower[] = {-1, 0}, upper[] = {1, 2}, value;
        struct observations observations = {0};
        nlopt_srand(42);
        nlopt_opt global = nlopt_create(sobol ? NLOPT_GN_MLSL_LDS : NLOPT_GN_MLSL, 2);
        nlopt_opt local = nlopt_create(NLOPT_LN_COBYLA, 2);
        assert(global && local);
        assert(nlopt_set_lower_bounds(global, lower) > 0);
        assert(nlopt_set_upper_bounds(global, upper) > 0);
        assert(nlopt_set_min_objective(global, quadratic, &observations) > 0);
        assert(nlopt_set_xtol_rel(local, 0.05) > 0);
        assert(nlopt_set_local_optimizer(global, local) > 0);
        assert(nlopt_set_maxeval(global, 80) > 0);
        assert(nlopt_optimize(global, x, &value) == NLOPT_MAXEVAL_REACHED);
        assert(observations.calls == 80 && nlopt_get_numevals(global) == 80);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 2; ++j)
                assert(fabs(observations.points[indices[i]][j] - points[sobol][i][j]) < 1e-10);
        for (int j = 0; j < 2; ++j)
            assert(fabs(x[j] - best[sobol][j]) < 1e-10);
        assert(fabs(value - ((x[0] - 0.2) * (x[0] - 0.2) +
                             3 * (x[1] - 0.7) * (x[1] - 0.7))) < 1e-12);
        nlopt_destroy(local);
        nlopt_destroy(global);
    }
}
