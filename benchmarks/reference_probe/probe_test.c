#define main nlopt_probe_main
#include "probe.c"
#undef main

#include <assert.h>
#include <stdint.h>
#include <string.h>

extern int nlopt_iurand(int n);
typedef struct nlopt_soboldata_s *nlopt_sobol;
extern nlopt_sobol nlopt_sobol_create(unsigned dimension);
extern void nlopt_sobol_destroy(nlopt_sobol sequence);
extern void nlopt_sobol_next01(nlopt_sobol sequence, double *point);
extern void nlopt_sobol_skip(nlopt_sobol sequence, unsigned n, double *point);

static void check_sobol_reference(unsigned dimension, int skip)
{
    nlopt_sobol sequence = nlopt_sobol_create(dimension);
    double *point = malloc(dimension * sizeof(*point));
    assert(sequence && point);
    if (skip)
        nlopt_sobol_skip(sequence, 10 * dimension + 4, point);
    uint32_t hash = 2166136261U;
    for (int i = 0; i < 80; ++i) {
        nlopt_sobol_next01(sequence, point);
        for (unsigned j = 0; j < dimension; ++j) {
            uint32_t bits = (uint32_t)(point[j] * 4294967296.0);
            hash = (hash ^ bits) * 16777619U;
        }
    }
    uint32_t expected = dimension == 1 ? 3954714117U :
                        dimension == 2 ? 4061691461U :
                        dimension == 13 ? 1949427973U :
                        skip ? 745569157U : 2530769797U;
    assert(hash == expected);
    nlopt_sobol_destroy(sequence);
    free(point);
}

static void check_nlopt_mt_reference(unsigned long seed)
{
    static const int expected[][13] = {
        { 1351727965, 581869302, 1742863087, 1438850938, 545404204,
          79864660, 1872842240, 2031410265, 610818241, 639913577,
          614957733, 1289910010, 2030369078 },
        { 1608637542, 1273642420, 1935803229, 787846414, 996406379,
          336967606, 1077437785, 108880612, 791707097, 1987059829,
          347346749, 1443023639, 1839596670 }
    };
    const int *sequence = expected[seed == 5489UL ? 0 : 1];
    int matched = 0;
    nlopt_srand(seed);
    for (int i = 0; i < 630; ++i) {
        int value = nlopt_iurand(0x7fffffff);
        if (i < 5 || i >= 622)
            assert(value == sequence[matched++]);
    }
    assert(matched == 13);
}

struct direct_trace {
    int calls;
    double points[5][2];
};

static double trace_direct(unsigned n, const double *x, double *gradient, void *data)
{
    struct direct_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    if (trace->calls < 5) {
        trace->points[trace->calls][0] = x[0];
        trace->points[trace->calls][1] = x[1];
    }
    ++trace->calls;
    return 0.0;
}

struct nlopt_direct_trace {
    int calls;
    int plateau;
};

static const double direct_smooth_trace[][2] = {
    {0.5, 0.5}, {0.16666666666666669, 0.5}, {0.83333333333333326, 0.5},
    {0.5, 0.16666666666666669}, {0.5, 0.83333333333333326},
    {0.16666666666666669, 0.16666666666666669},
    {0.16666666666666669, 0.83333333333333326},
    {0.05555555555555558, 0.83333333333333326},
    {0.27777777777777779, 0.83333333333333326},
    {0.16666666666666669, 0.7222222222222221},
    {0.16666666666666669, 0.94444444444444442},
    {0.83333333333333326, 0.16666666666666669},
    {0.83333333333333326, 0.83333333333333326},
    {0.05555555555555558, 0.7222222222222221},
    {0.27777777777777779, 0.7222222222222221},
    {0.05555555555555558, 0.5}, {0.27777777777777779, 0.5},
    {0.16666666666666669, 0.3888888888888889},
    {0.16666666666666669, 0.61111111111111116},
    {0.12962962962962965, 0.7222222222222221},
    {0.20370370370370372, 0.7222222222222221},
    {0.16666666666666669, 0.68518518518518512},
    {0.16666666666666669, 0.75925925925925908},
    {0.05555555555555558, 0.61111111111111116},
    {0.27777777777777779, 0.61111111111111116},
    {0.3888888888888889, 0.83333333333333326},
    {0.61111111111111116, 0.83333333333333326},
    {0.5, 0.7222222222222221}, {0.5, 0.94444444444444442},
    {0.20370370370370372, 0.68518518518518512},
    {0.20370370370370372, 0.75925925925925908},
    {0.24074074074074076, 0.7222222222222221},
    {0.31481481481481483, 0.7222222222222221},
    {0.27777777777777779, 0.68518518518518512},
    {0.27777777777777779, 0.75925925925925908},
    {0.3888888888888889, 0.7222222222222221},
    {0.3888888888888889, 0.94444444444444442},
    {0.3888888888888889, 0.5}, {0.61111111111111116, 0.5},
    {0.5, 0.3888888888888889}
};

static const double direct_plateau_trace[][2] = {
    {0.5, 0.5}, {0.16666666666666669, 0.5}, {0.83333333333333326, 0.5},
    {0.5, 0.16666666666666669}, {0.5, 0.83333333333333326},
    {0.3888888888888889, 0.5}, {0.61111111111111116, 0.5},
    {0.5, 0.3888888888888889}, {0.5, 0.61111111111111116},
    {0.3888888888888889, 0.16666666666666669},
    {0.61111111111111116, 0.16666666666666669},
    {0.5, 0.05555555555555558}, {0.5, 0.27777777777777779},
    {0.3888888888888889, 0.83333333333333326},
    {0.61111111111111116, 0.83333333333333326},
    {0.5, 0.7222222222222221}, {0.5, 0.94444444444444442},
    {0.16666666666666669, 0.16666666666666669},
    {0.16666666666666669, 0.83333333333333326},
    {0.83333333333333326, 0.16666666666666669},
    {0.83333333333333326, 0.83333333333333326},
    {0.46296296296296297, 0.5}, {0.53703703703703698, 0.5},
    {0.5, 0.46296296296296297}, {0.5, 0.53703703703703698}
};

static double trace_nlopt_direct(unsigned n, const double *x, double *gradient, void *data)
{
    struct nlopt_direct_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    const double (*expected)[2] = trace->plateau ? direct_plateau_trace : direct_smooth_trace;
    for (unsigned i = 0; i < n; ++i)
        assert(fabs(x[i] - expected[trace->calls][i]) < 1e-12);
    ++trace->calls;
    if (trace->plateau) return 1.0;
    return (x[0] - 0.2) * (x[0] - 0.2) +
           3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_nlopt_direct_trace(int plateau)
{
    double x[] = { 0.2, 0.8 }, lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
    double value;
    struct nlopt_direct_trace trace = { 0, plateau };
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_nlopt_direct, &trace) > 0);
    const int limit = plateau ? 25 : 40;
    assert(nlopt_set_maxeval(opt, limit) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == limit);
    assert(fabs(value - (plateau ? 1.0 : 0.00067215363511660003)) < 1e-12);
    nlopt_destroy(opt);
}

static void check_nlopt_direct_initial_stop(nlopt_algorithm algorithm, int target)
{
    const double lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 }, value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_set_maxeval(opt, target ? 10 : 1) > 0);
    if (target) assert(nlopt_set_stopval(opt, 1.0) > 0);
    assert(nlopt_optimize(opt, x, &value) ==
           (target ? NLOPT_STOPVAL_REACHED : NLOPT_MAXEVAL_REACHED));
    assert(trace.calls == 2);
    nlopt_destroy(opt);
}

static const double direct_3d_initial[][3] = {
    {0, 0.5, 1}, {-1.3333333333333333, 0.5, 1}, {1.333333333333333, 0.5, 1},
    {0, 0.16666666666666669, 1}, {0, 0.83333333333333326, 1},
    {0, 0.5, -0.33333333333333326}, {0, 0.5, 2.333333333333333},
    {-1.3333333333333333, 0.83333333333333326, 1},
    {1.333333333333333, 0.83333333333333326, 1},
    {0, 0.83333333333333326, -0.33333333333333326},
    {0, 0.83333333333333326, 2.333333333333333},
    {-1.3333333333333333, 0.16666666666666669, 1},
    {1.333333333333333, 0.16666666666666669, 1}
};

static double trace_nlopt_direct_3d(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 3 && gradient == NULL);
    ++*calls;
    if (*calls <= 13)
        for (unsigned i = 0; i < n; ++i)
            assert(fabs(x[i] - direct_3d_initial[*calls - 1][i]) < 1e-12);
    if (*calls == 30) {
        assert(fabs(x[0]) < 1e-12 && fabs(x[1] - 1.0 / 6.0) < 1e-12);
        assert(fabs(x[2] + 1.0 / 3.0) < 1e-12);
    }
    if (*calls == 50) {
        assert(fabs(x[0] + 4.0 / 9.0) < 1e-12 && fabs(x[1] - 5.0 / 6.0) < 1e-12);
        assert(fabs(x[2] - 1.0 / 9.0) < 1e-12);
    }
    if (*calls == 90) {
        assert(fabs(x[0] + 4.0 / 9.0) < 1e-12 && fabs(x[1] - 1.0 / 6.0) < 1e-12);
        assert(fabs(x[2] + 1.0 / 3.0) < 1e-12);
    }
    return (x[0] - 0.1) * (x[0] - 0.1) +
           3.0 * (x[1] - 0.7) * (x[1] - 0.7) +
           2.0 * (x[2] - 0.35) * (x[2] - 0.35);
}

static void check_nlopt_direct_3d(void)
{
    const double lower[] = { -2.0, 0.0, -1.0 }, upper[] = { 2.0, 1.0, 3.0 };
    double x[] = { 0.0, 0.5, 1.0 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_nlopt_direct_3d, &calls) > 0);
    assert(nlopt_set_maxeval(opt, 90) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(calls == 90);
    assert(fabs(value - 0.0031054717268708845) < 1e-12);
    nlopt_destroy(opt);
}

static double nlopt_direct_epsilon_objective(unsigned n, const double *x,
                                             double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    ++*calls;
    return (x[0] - 0.2) * (x[0] - 0.2) +
           3.0 * (x[1] - 0.7) * (x[1] - 0.7) + 1.0;
}

static void check_nlopt_direct_epsilon(void)
{
    const double lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, nlopt_direct_epsilon_objective, &calls) > 0);
    assert(nlopt_set_param(opt, "magic_eps", 0.1) > 0);
    assert(nlopt_set_maxeval(opt, 80) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(calls == 80);
    assert(fabs(x[0] - 0.20370370370370372) < 1e-12);
    assert(fabs(x[1] - 0.7222222222222221) < 1e-12);
    assert(fabs(value - 1.0014951989026064) < 1e-12);
    nlopt_destroy(opt);
}

static const double direct_l_smooth_trace[][2] = {
    {0.5, 0.5}, {0.16666666666666669, 0.5}, {0.83333333333333326, 0.5},
    {0.5, 0.16666666666666669}, {0.5, 0.83333333333333326},
    {0.16666666666666669, 0.16666666666666669},
    {0.16666666666666669, 0.83333333333333326},
    {0.05555555555555558, 0.83333333333333326},
    {0.27777777777777779, 0.83333333333333326},
    {0.16666666666666669, 0.7222222222222221},
    {0.16666666666666669, 0.94444444444444442},
    {0.83333333333333326, 0.16666666666666669},
    {0.83333333333333326, 0.83333333333333326},
    {0.05555555555555558, 0.7222222222222221},
    {0.27777777777777779, 0.7222222222222221},
    {0.12962962962962965, 0.7222222222222221},
    {0.20370370370370372, 0.7222222222222221},
    {0.16666666666666669, 0.68518518518518512},
    {0.16666666666666669, 0.75925925925925908},
    {0.05555555555555558, 0.5}, {0.27777777777777779, 0.5},
    {0.16666666666666669, 0.3888888888888889},
    {0.16666666666666669, 0.61111111111111116},
    {0.20370370370370372, 0.68518518518518512},
    {0.20370370370370372, 0.75925925925925908},
    {0.05555555555555558, 0.61111111111111116},
    {0.27777777777777779, 0.61111111111111116},
    {0.19135802469135804, 0.68518518518518512},
    {0.2160493827160494, 0.68518518518518512},
    {0.20370370370370372, 0.67283950617283939},
    {0.20370370370370372, 0.69753086419753085},
    {0.12962962962962965, 0.68518518518518512},
    {0.12962962962962965, 0.75925925925925908},
    {0.3888888888888889, 0.83333333333333326},
    {0.61111111111111116, 0.83333333333333326},
    {0.5, 0.7222222222222221}, {0.5, 0.94444444444444442},
    {0.19135802469135804, 0.69753086419753085},
    {0.2160493827160494, 0.69753086419753085},
    {0.24074074074074076, 0.7222222222222221}
};

static const double direct_l_plateau_trace[][2] = {
    {0.5, 0.5}, {0.16666666666666669, 0.5}, {0.83333333333333326, 0.5},
    {0.5, 0.16666666666666669}, {0.5, 0.83333333333333326},
    {0.3888888888888889, 0.5}, {0.61111111111111116, 0.5},
    {0.5, 0.3888888888888889}, {0.5, 0.61111111111111116},
    {0.16666666666666669, 0.16666666666666669},
    {0.16666666666666669, 0.83333333333333326},
    {0.46296296296296297, 0.5}, {0.53703703703703698, 0.5},
    {0.5, 0.46296296296296297}, {0.5, 0.53703703703703698},
    {0.3888888888888889, 0.16666666666666669},
    {0.61111111111111116, 0.16666666666666669},
    {0.5, 0.05555555555555558}, {0.5, 0.27777777777777779},
    {0.83333333333333326, 0.16666666666666669},
    {0.83333333333333326, 0.83333333333333326},
    {0.48765432098765432, 0.5}, {0.51234567901234573, 0.5},
    {0.5, 0.48765432098765432}, {0.5, 0.51234567901234573}
};

static double trace_nlopt_direct_l(unsigned n, const double *x, double *gradient, void *data)
{
    struct nlopt_direct_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    const double (*expected)[2] = trace->plateau ? direct_l_plateau_trace : direct_l_smooth_trace;
    for (unsigned i = 0; i < n; ++i)
        assert(fabs(x[i] - expected[trace->calls][i]) < 1e-12);
    ++trace->calls;
    if (trace->plateau) return 1.0;
    return (x[0] - 0.2) * (x[0] - 0.2) +
           3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_nlopt_direct_l_trace(int plateau)
{
    const double lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 }, value;
    struct nlopt_direct_trace trace = { 0, plateau };
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT_L, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_nlopt_direct_l, &trace) > 0);
    int limit = plateau ? 25 : 40;
    assert(nlopt_set_maxeval(opt, limit) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == limit);
    assert(fabs(value - (plateau ? 1.0 : 3.2007315957932784e-05)) < 1e-12);
    nlopt_destroy(opt);
}

static const double direct_noscal_trace[][2] = {
    {0, 0}, {-6, 0}, {6, 0}, {-2, 0}, {2, 0},
    {1.3333333333333335, 0}, {2.6666666666666665, 0},
    {2, -0.66666666666666663}, {2, 0.66666666666666663}, {4, 0}, {8, 0},
    {1.3333333333333335, 0.66666666666666663},
    {2.6666666666666665, 0.66666666666666663}, {-8, 0}, {-4, 0},
    {1.1111111111111112, 0.66666666666666663},
    {1.5555555555555558, 0.66666666666666663},
    {1.3333333333333335, 0.44444444444444442},
    {1.3333333333333335, 0.88888888888888884},
    {-0.66666666666666663, 0}, {0.66666666666666663, 0},
    {0, -0.66666666666666663}, {0, 0.66666666666666663},
    {1.1111111111111112, 0.44444444444444442},
    {1.1111111111111112, 0.88888888888888884},
    {-0.66666666666666663, 0.66666666666666663},
    {0.66666666666666663, 0.66666666666666663},
    {1.0370370370370372, 0.66666666666666663},
    {1.1851851851851851, 0.66666666666666663},
    {1.1111111111111112, 0.59259259259259256},
    {1.1111111111111112, 0.7407407407407407},
    {1.5555555555555558, 0.44444444444444442},
    {1.5555555555555558, 0.88888888888888884},
    {1.3333333333333335, -0.66666666666666663},
    {2.6666666666666665, -0.66666666666666663},
    {1.1851851851851851, 0.59259259259259256},
    {1.1851851851851851, 0.7407407407407407},
    {0.44444444444444442, 0.66666666666666663},
    {0.88888888888888884, 0.66666666666666663},
    {0.66666666666666663, 0.44444444444444442}
};

static double trace_nlopt_direct_noscal(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    for (unsigned i = 0; i < n; ++i)
        assert(fabs(x[i] - direct_noscal_trace[*calls][i]) < 1e-12);
    ++*calls;
    return (x[0] - 1.2) * (x[0] - 1.2) +
           3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_nlopt_direct_noscal_trace(nlopt_algorithm algorithm)
{
    const double lower[] = { -9.0, -1.0 }, upper[] = { 9.0, 1.0 };
    double x[] = { 0.0, 0.0 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_nlopt_direct_noscal, &calls) > 0);
    assert(nlopt_set_maxeval(opt, 40) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(calls == 40);
    assert(fabs(value - 0.0035528120713305888) < 1e-12);
    nlopt_destroy(opt);
}

static const double random_direct_trace[2][35][2] = {
    {
      {0.5, 0.5}, {1.0/6, 0.5}, {5.0/6, 0.5}, {1.0/6, 1.0/6},
      {1.0/6, 5.0/6}, {1.0/6, 13.0/18}, {1.0/6, 17.0/18},
      {0.5, 1.0/6}, {0.5, 5.0/6}, {1.0/18, 13.0/18}, {5.0/18, 13.0/18},
      {5.0/6, 1.0/6}, {5.0/6, 5.0/6}, {7.0/54, 13.0/18}, {11.0/54, 13.0/18},
      {1.0/18, 5.0/6}, {5.0/18, 5.0/6}, {11.0/54, 37.0/54}, {11.0/54, 41.0/54},
      {1.0/18, 0.5}, {5.0/18, 0.5}, {31.0/162, 37.0/54}, {35.0/162, 37.0/54},
      {1.0/6, 37.0/54}, {1.0/6, 41.0/54}, {1.0/6, 7.0/18}, {1.0/6, 11.0/18},
      {11.0/54, 109.0/162}, {11.0/54, 113.0/162}, {7.0/54, 37.0/54},
      {7.0/54, 41.0/54}, {5.0/18, 7.0/18}, {5.0/18, 11.0/18},
      {11.0/54, 337.0/486}, {11.0/54, 341.0/486}
    },
    {
      {0.5, 0.5}, {0.5, 1.0/6}, {0.5, 5.0/6}, {1.0/6, 5.0/6},
      {5.0/6, 5.0/6}, {1.0/18, 5.0/6}, {5.0/18, 5.0/6},
      {1.0/6, 0.5}, {5.0/6, 0.5}, {1.0/6, 13.0/18}, {1.0/6, 17.0/18},
      {1.0/6, 1.0/6}, {5.0/6, 1.0/6}, {1.0/6, 37.0/54}, {1.0/6, 41.0/54},
      {5.0/18, 13.0/18}, {5.0/18, 17.0/18}, {7.0/54, 37.0/54}, {11.0/54, 37.0/54},
      {1.0/18, 13.0/18}, {1.0/18, 17.0/18}, {31.0/162, 37.0/54},
      {35.0/162, 37.0/54}, {7.0/54, 13.0/18}, {11.0/54, 13.0/18},
      {1.0/18, 0.5}, {5.0/18, 0.5}, {11.0/54, 109.0/162}, {11.0/54, 113.0/162},
      {5.0/18, 37.0/54}, {5.0/18, 41.0/54}, {1.0/6, 7.0/18}, {1.0/6, 11.0/18},
      {97.0/486, 113.0/162}, {101.0/486, 113.0/162}
    }
};

struct random_direct_data {
    int calls;
    int seed_index;
};

static double trace_nlopt_random_direct(unsigned n, const double *x, double *gradient, void *data)
{
    struct random_direct_data *trace = data;
    assert(n == 2 && gradient == NULL);
    assert(trace->calls < 35);
    for (unsigned i = 0; i < n; ++i)
        assert(fabs(x[i] - random_direct_trace[trace->seed_index][trace->calls][i]) < 1e-12);
    ++trace->calls;
    return (x[0] - 0.2) * (x[0] - 0.2) +
           3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_nlopt_random_direct(unsigned long seed)
{
    const double lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 }, value;
    struct random_direct_data trace = { 0, seed == 42UL ? 0 : 1 };
    nlopt_srand(seed);
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT_L_RAND, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_nlopt_random_direct, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 35) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 35);
    assert(fabs(value - (seed == 42UL ? 2.1846263272875255e-05 :
                        1.8459245711188521e-05)) < 1e-12);
    nlopt_destroy(opt);
}

static void check_nlopt_direct_tolerance(nlopt_algorithm algorithm, int scenario)
{
    static const int expected_calls[4][5] = {
        {7, 7, 7, 7, 19}, {7, 7, 7, 7, 15},
        {5, 5, 5, 5, 17}, {7, 7, 7, 7, 15}
    };
    const double lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, nlopt_direct_epsilon_objective, &calls) > 0);
    assert(nlopt_set_maxeval(opt, 1000) > 0);
    if (scenario == 0) assert(nlopt_set_ftol_abs(opt, 0.1) > 0);
    if (scenario == 1) assert(nlopt_set_ftol_rel(opt, 0.1) > 0);
    if (scenario == 2) assert(nlopt_set_xtol_abs1(opt, 0.5) > 0);
    if (scenario == 3) assert(nlopt_set_xtol_rel(opt, 0.5) > 0);
    if (scenario == 4) {
        const double tolerances[] = { 0.6, 0.2 };
        assert(nlopt_set_xtol_abs(opt, tolerances) > 0);
    }
    int status = nlopt_optimize(opt, x, &value);
    assert(status == (scenario < 2 ? NLOPT_FTOL_REACHED : NLOPT_XTOL_REACHED));
    assert(calls == expected_calls[(int)algorithm][scenario]);
    double expected_x = scenario == 4 && algorithm == NLOPT_GN_DIRECT_L_RAND
        ? 0.20370370370370372 : 0.16666666666666669;
    double expected_y = scenario == 4 ? 0.7222222222222221 : 0.83333333333333326;
    double expected_value = scenario != 4 ? 1.0544444444444445 :
        algorithm == NLOPT_GN_DIRECT_L_RAND ? 1.0014951989026064 : 1.0025925925925925;
    assert(fabs(x[0] - expected_x) < 1e-12);
    assert(fabs(x[1] - expected_y) < 1e-12);
    assert(fabs(value - expected_value) < 1e-12);
    nlopt_destroy(opt);
}

static double nlopt_direct_fixed_axis_objective(unsigned n, const double *x,
                                                 double *gradient, void *data)
{
    int *calls = data;
    assert(n == 3 && gradient == NULL);
    ++*calls;
    return (x[0] - 1.2) * (x[0] - 1.2) +
           3.0 * (x[2] - 0.7) * (x[2] - 0.7) + 1.0;
}

static void check_direct_fixed_axis_tolerance(nlopt_algorithm algorithm)
{
    const double lower[] = { -9.0, 3.0, -1.0 }, upper[] = { 9.0, 3.0, 1.0 };
    const double tolerances[] = { 4.5, 100.0, 0.4 };
    double x[] = { 0.0, 3.0, 0.0 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(algorithm, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, nlopt_direct_fixed_axis_objective, &calls) > 0);
    assert(nlopt_set_maxeval(opt, 1000) > 0);
    assert(nlopt_set_xtol_abs(opt, tolerances) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_XTOL_REACHED);
    assert(calls == (algorithm == NLOPT_GN_DIRECT ? 19 : 589));
    assert(fabs(x[0] - (algorithm == NLOPT_GN_DIRECT ? 2.0 : 1.199999832739874)) < 1e-12);
    assert(x[1] == 3.0);
    assert(fabs(x[2] - (algorithm == NLOPT_GN_DIRECT ? 0.66666666666666652
                                                        : 0.69999993727745247)) < 1e-12);
    assert(fabs(value - (algorithm == NLOPT_GN_DIRECT ? 1.6433333333333335
                                                       : 1.0000000000000397)) < 1e-12);
    nlopt_destroy(opt);
}

static double nlopt_direct_equal_target(unsigned n, const double *x,
                                        double *gradient, void *data)
{
    int *calls = data;
    assert(n == 1 && gradient == NULL);
    ++*calls;
    return x[0] < 0.1 ? 0.0 : 1.0;
}

static void check_direct_equal_target(void)
{
    const double lower[] = { 0.0 }, upper[] = { 1.0 };
    double x[] = { 0.5 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT, 1);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, nlopt_direct_equal_target, &calls) > 0);
    assert(nlopt_set_stopval(opt, 0.0) > 0);
    assert(nlopt_set_maxeval(opt, 100) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_FTOL_REACHED);
    assert(calls == 9);
    assert(fabs(x[0] - 0.05555555555555558) < 1e-12);
    assert(value == 0.0);
    nlopt_destroy(opt);
}

static double nlopt_direct_flat(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 1 && x != NULL && gradient == NULL);
    ++*calls;
    return 1.0;
}

static void check_direct_tolerance_priority(void)
{
    const double lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, nlopt_direct_epsilon_objective, &calls) > 0);
    assert(nlopt_set_xtol_abs1(opt, 0.5) > 0);
    assert(nlopt_set_ftol_abs(opt, 0.5) > 0);
    assert(nlopt_set_maxeval(opt, 100) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_XTOL_REACHED);
    assert(calls == 7);
    nlopt_destroy(opt);
    calls = 0;
    opt = nlopt_create(NLOPT_GN_DIRECT, 1);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, nlopt_direct_flat, &calls) > 0);
    assert(nlopt_set_ftol_abs(opt, 0.5) > 0);
    assert(nlopt_set_maxeval(opt, 20) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(calls == 20);
    nlopt_destroy(opt);
}

static const double crs_trace[2][16][2] = {
    {
      {0.8, 1.8}, {-0.25091976230527502, 1.9014286128198323},
      {0.46398788362281018, 1.1973169683940732}, {-0.68796271911512696, 0.31198904067240529},
      {-0.88383277566360108, 1.7323522915498704}, {0.20223002348641761, 1.416145155592091},
      {-0.95883101140839511, 1.9398197043239886}, {1, 1.581171812801982},
      {1, 1.0958883555742407}, {1, 1.9812162832959086},
      {0.232460120021865, 0.96902264491337775}, {-0.91949048271607214, 0.083694717191709844},
      {0.22095666489845367, 1.0482345636579606}, {0.34305956503419649, 0.79226178051268659},
      {0.18253036019015487, 0.63717990392007073}, {0.0012537100747109509, 0.55725558349683835}
    },
    {
      {0.8, 1.8}, {-0.80493279650109684, 1.5224994333497126},
      {-0.50612405366734592, 0.27626337495263908}, {-0.33710687345813706, 0.16599913001378575},
      {0.34395416256093325, 1.6131875963233151}, {0.965483829088428, 1.2713214695937052},
      {-0.56815348790563935, 1.0980548641685592}, {1, 0.44952998037778502},
      {0.7689533855524977, 1.3815857145325585}, {1, 0.33926573543893168},
      {1, 0}, {1, 0.87485728682442299},
      {-0.45607846808106345, 0.15515973066882061}, {-0.29722452551170475, 0.72121422032706572},
      {1, 0.59034981004727982}, {0, 0}
    }
};

struct crs_trace_data { int calls; int seed_index; };

static double trace_crs2(unsigned n, const double *x, double *gradient, void *data)
{
    struct crs_trace_data *trace = data;
    assert(n == 2 && gradient == NULL);
    int i = trace->calls++;
    int slot = i < 12 ? i : i == 19 ? 12 : i == 29 ? 13 : i == 39 ? 14 : i == 41 ? 15 : -1;
    if (slot >= 0)
        for (int j = 0; j < 2; ++j)
            assert(fabs(x[j] - crs_trace[trace->seed_index][slot][j]) < 1e-12);
    return (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_crs2_trace(unsigned long seed)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct crs_trace_data trace = { 0, seed == 42UL ? 0 : 1 };
    nlopt_srand(seed);
    nlopt_opt opt = nlopt_create(NLOPT_GN_CRS2_LM, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 7) > 0);
    assert(nlopt_set_maxeval(opt, 40) > 0);
    assert(nlopt_set_min_objective(opt, trace_crs2, &trace) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == (seed == 42UL ? 42 : 40));
    assert(fabs(value - (seed == 42UL ? 0.012144281729560343 : 0.032661810770891316)) < 1e-12);
    nlopt_destroy(opt);
}

static double crs_plateau(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 1 && gradient == NULL);
    ++*calls;
    return x[0] < 0.0 ? 0.0 : 1.0;
}

static void check_crs2_plateau(void)
{
    const double lower[] = { -1.0 }, upper[] = { 1.0 };
    double x[] = { 0.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_CRS2_LM, 1);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 4) > 0);
    assert(nlopt_set_maxeval(opt, 100) > 0);
    assert(nlopt_set_min_objective(opt, crs_plateau, &calls) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(calls == 100);
    assert(fabs(x[0] - -0.25091976230527502) < 1e-12);
    assert(value == 0.0);
    nlopt_destroy(opt);
}

static double trace_crs2_fixed(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 3 && x[1] == 3.0);
    const double compact[] = { x[0], x[2] };
    return trace_crs2(2, compact, gradient, data);
}

static void check_crs2_fixed(void)
{
    const double lower[] = { -1.0, 3.0, 0.0 }, upper[] = { 1.0, 3.0, 2.0 };
    double x[] = { 0.8, 3.0, 1.8 }, value;
    struct crs_trace_data trace = { 0, 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_CRS2_LM, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 7) > 0);
    assert(nlopt_set_maxeval(opt, 40) > 0);
    assert(nlopt_set_min_objective(opt, trace_crs2_fixed, &trace) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 42);
    assert(fabs(value - 0.012144281729560343) < 1e-12);
    nlopt_destroy(opt);
}

static double crs_tolerance_objective(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    ++*calls;
    return (x[0] - 0.2) * (x[0] - 0.2) +
           3.0 * (x[1] - 0.7) * (x[1] - 0.7) + 1.0;
}

static void check_crs2_tolerance(int scenario)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_CRS2_LM, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 7) > 0);
    assert(nlopt_set_maxeval(opt, scenario == 7 ? 19 : 1000) > 0);
    assert(nlopt_set_min_objective(opt, crs_tolerance_objective, &calls) > 0);
    if (scenario == 0) assert(nlopt_set_ftol_abs(opt, 0.1) > 0);
    if (scenario == 1) assert(nlopt_set_ftol_rel(opt, 0.1) > 0);
    if (scenario == 2) assert(nlopt_set_xtol_abs1(opt, 0.1) > 0);
    if (scenario == 3) assert(nlopt_set_xtol_rel(opt, 0.1) > 0);
    if (scenario == 4) {
        const double tolerances[] = { 0.2, 0.05 };
        assert(nlopt_set_xtol_abs(opt, tolerances) > 0);
    }
    if (scenario == 5) {
        const double weights[] = { 0.1, 10.0 };
        assert(nlopt_set_x_weights(opt, weights) > 0);
        assert(nlopt_set_xtol_rel(opt, 0.2) > 0);
    }
    if (scenario == 6) {
        assert(nlopt_set_ftol_abs(opt, 1.0) > 0);
        assert(nlopt_set_xtol_abs1(opt, 0.5) > 0);
    }
    if (scenario == 7) assert(nlopt_set_ftol_abs(opt, 0.1) > 0);
    static const int expected_calls[] = { 19, 19, 40, 40, 40, 26, 11, 19 };
    const int function_case = scenario < 2 || scenario >= 6;
    const double expected_x = scenario == 6 ? 0.232460120021865 :
        function_case ? 0.5556711142101457 :
        scenario == 5 ? 0.37267928412671847 : 0.18253036019015487;
    const double expected_y = scenario == 6 ? 0.96902264491337775 :
        function_case ? 0.63481691016572261 :
        scenario == 5 ? 0.7112390054066714 : 0.63717990392007073;
    const double expected_value = scenario == 6 ? 1.2181732098204019 :
        function_case ? 1.139248447084517 :
        scenario == 5 ? 1.0301970808941094 : 1.0121442817295603;
    assert(nlopt_optimize(opt, x, &value) ==
           (scenario == 7 ? NLOPT_MAXEVAL_REACHED :
            function_case ? NLOPT_FTOL_REACHED : NLOPT_XTOL_REACHED));
    assert(calls == expected_calls[scenario]);
    assert(fabs(x[0] - expected_x) < 1e-12);
    assert(fabs(x[1] - expected_y) < 1e-12);
    assert(fabs(value - expected_value) < 1e-12);
    nlopt_destroy(opt);
}

static double crs_fixed_tolerance_objective(unsigned n, const double *x,
                                            double *gradient, void *data)
{
    assert(n == 3 && x[1] == 3.0);
    const double compact[] = { x[0], x[2] };
    return crs_tolerance_objective(2, compact, gradient, data);
}

static void check_crs2_fixed_weights(void)
{
    const double lower[] = { -1.0, 3.0, 0.0 }, upper[] = { 1.0, 3.0, 2.0 };
    const double weights[] = { 0.1, 10.0, 0.2 };
    double x[] = { 0.8, 3.0, 1.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_CRS2_LM, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 7) > 0);
    assert(nlopt_set_maxeval(opt, 1000) > 0);
    assert(nlopt_set_xtol_rel(opt, 0.2) > 0);
    assert(nlopt_set_x_weights(opt, weights) > 0);
    assert(nlopt_set_min_objective(opt, crs_fixed_tolerance_objective, &calls) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_XTOL_REACHED);
    assert(calls == 26);
    assert(fabs(value - 1.0301970808941094) < 1e-12);
    nlopt_destroy(opt);
}

static const double esch_trace[2][15][2] = {
    {
      {0.8, 1.8}, {0.06405332162065025, 0.3748287485850379},
      {-0.62510285556076217, 1.4473507881344965}, {0.065759369993525274, 1.1532052575030405},
      {0.06405332162065025, 0.3748287485850379}, {0.06405332162065025, 1.4473507881344965},
      {-0.62510285556076217, 1.1532052575030405}, {0.2911272154545399, 1.4473507881344965},
      {-0.62510285556076217, 1.4473507881344965}, {0.8, 1.4473507881344965},
      {0.06405332162065025, 0.3748287485850379}, {0.06405332162065025, 0.13435392349940681},
      {0.065759369993525274, 0.28271158573117183},
      {0.06405332162065025, 0.52494567058267161},
      {0.06405332162065025, 0.3748287485850379}
    },
    {
      {0.8, 1.8}, {-0.79611464805919496, 0.43157880571851653},
      {-0.88294384279662919, 0.74955309756392918}, {0.11996258537147009, 1.2876217669404144},
      {-0.79611464805919496, 0.43157880571851653}, {0.8, 1.1357899105652969},
      {0.8, 0.74955309756392918}, {0.8, 1.2876217669404144},
      {-0.79611464805919496, 1.8}, {0.11996258537147009, 0.43157880571851653},
      {0.8, 0.74955309756392918}, {0.8, 1.1357899105652969},
      {0.064597860083106529, 0.43157880571851653},
      {0.11996258537147009, 0.43157880571851653},
      {0.11996258537147009, 0.43157880571851653}
    }
};

struct esch_trace_data { int calls; int seed_index; };

static double trace_esch(unsigned n, const double *x, double *gradient, void *data)
{
    struct esch_trace_data *trace = data;
    assert(n == 2 && gradient == NULL);
    int i = trace->calls++;
    int slot = i < 12 ? i : i == 19 ? 12 : i == 28 ? 13 : i == 33 ? 14 : -1;
    if (slot >= 0)
        for (int j = 0; j < 2; ++j)
            assert(fabs(x[j] - esch_trace[trace->seed_index][slot][j]) < 1e-12);
    return (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_esch_trace(unsigned long seed)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct esch_trace_data trace = { 0, seed == 42UL ? 0 : 1 };
    nlopt_srand(seed);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ESCH, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 4) > 0);
    assert(nlopt_set_maxeval(opt, 34) > 0);
    assert(nlopt_set_min_objective(opt, trace_esch, &trace) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 34);
    assert(fabs(value - (seed == 42UL ? 0.11041355410562989 : 0.22255580035891284)) < 1e-12);
    nlopt_destroy(opt);
}

static double trace_esch_fixed(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 3 && x[1] == 3.0);
    const double compact[] = { x[0], x[2] };
    return trace_esch(2, compact, gradient, data);
}

static void check_esch_fixed(void)
{
    const double lower[] = { -1.0, 3.0, 0.0 }, upper[] = { 1.0, 3.0, 2.0 };
    double x[] = { 0.8, 3.0, 1.8 }, value;
    struct esch_trace_data trace = { 0, 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ESCH, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 4) > 0);
    assert(nlopt_set_maxeval(opt, 34) > 0);
    assert(nlopt_set_min_objective(opt, trace_esch_fixed, &trace) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 34);
    assert(fabs(value - 0.11041355410562989) < 1e-12);
    nlopt_destroy(opt);
}

static void check_esch_initial(double target, nlopt_result expected)
{
    const double lower[] = { -1.0 }, upper[] = { 1.0 };
    double x[] = { 0.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ESCH, 1);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_set_stopval(opt, target) > 0);
    assert(nlopt_set_min_objective(opt, crs_plateau, &calls) > 0);
    assert(nlopt_optimize(opt, x, &value) == expected);
    assert(calls == 1 && x[0] == 0.8 && value == 1.0);
    nlopt_destroy(opt);
}

static const double isres_trace[2][18][2] = {
    {
      {0.8, 1.8}, {0.46398788362281018, 1.1973169683940732},
      {-0.68796271911512696, 0.31198904067240529}, {-0.88383277566360108, 1.7323522915498704},
      {0.20223002348641761, 1.416145155592091}, {-0.95883101140839511, 1.9398197043239886},
      {0.66488528160084348, 0.42467822135655231}, {-0.63635006558579876, 0.36680901970686763},
      {-0.39151551408092455, 1.0495128632644757}, {-0.13610996271576847, 0.58245828039608383},
      {0.22370578944475894, 0.27898772130408367}, {-0.41571070292956369, 0.7327236865873834},
      {0.98558844331706674, 0.23866663494750628}, {-0.0076806851787529773, 0.59060419806957842},
      {0.061443957823843598, 0.85171834945812763}, {0.74920718044323709, 0.45662019238306928},
      {0.30839405450775248, 0.2840769419674784}, {0.031154621620544762, 0.27810599353754295}
    },
    {
      {0.8, 1.8}, {-0.50612405366734592, 0.27626337495263908},
      {-0.33710687345813706, 0.16599913001378575}, {0.34395416256093325, 1.6131875963233151},
      {0.965483829088428, 1.2713214695937052}, {-0.56815348790563935, 1.0980548641685592},
      {0.091119916018452152, 0.46815214629400326}, {-0.77254831398584112, 0.99931853409790938},
      {-0.69578315515642397, 1.0653721611145393}, {-0.22598646310690196, 1.3766547668443287},
      {-0.25414568718321418, 1.8923200899267851}, {0.55471583621341392, 1.2160686061349089},
      {-0.086361180373279806, 0.90343881702223805}, {-0.4203020940763077, 0.45453362197144442},
      {0.96809642560194065, 1.4862412538338261}, {-0.73636256022908919, 1.4593521840675669},
      {0.27302526772598146, 0.54155785773884624}, {0.70648300308117906, 1.4126845177806677}
    }
};

struct isres_trace_data { int calls; int seed_index; };

static double trace_isres(unsigned n, const double *x, double *gradient, void *data)
{
    struct isres_trace_data *trace = data;
    assert(n == 2 && gradient == NULL);
    int i = trace->calls++;
    int slot = i < 12 ? i : i == 14 ? 12 : i == 19 ? 13 : i == 27 ? 14 :
        i == 28 ? 15 : i == 33 ? 16 : i == 41 ? 17 : -1;
    if (slot >= 0)
        for (int j = 0; j < 2; ++j)
            assert(fabs(x[j] - isres_trace[trace->seed_index][slot][j]) < 1e-12);
    return (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static double trace_isres_inequality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient == NULL);
    return x[0] + x[1] - 0.8;
}

static double trace_isres_equality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient == NULL);
    return x[0] - x[1] - 0.1;
}

static void check_isres_trace(unsigned long seed)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct isres_trace_data trace = { 0, seed == 42UL ? 0 : 1 };
    nlopt_srand(seed);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ISRES, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 14) > 0);
    assert(nlopt_set_maxeval(opt, 42) > 0);
    assert(nlopt_set_min_objective(opt, trace_isres, &trace) > 0);
    assert(nlopt_add_inequality_constraint(opt, trace_isres_inequality, NULL, 0.05) > 0);
    assert(nlopt_add_equality_constraint(opt, trace_isres_equality, NULL, 0.05) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 42);
    assert(fabs(value - (seed == 42UL ? 0.53072524166200252 : 0.080644427059362284)) < 1e-12);
    nlopt_destroy(opt);
}

static double trace_isres_unconstrained(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    int i = (*calls)++;
    const double expected[][2] = {
        {0.8, 1.8}, {0.46398788362281018, 1.1973169683940732},
        {-0.68796271911512696, 0.31198904067240529}, {-0.88383277566360108, 1.7323522915498704},
        {0.20223002348641761, 1.416145155592091}, {-0.95883101140839511, 1.9398197043239886},
        {0.66488528160084348, 0.42467822135655231}, {-0.73311031665610171, 1.0165284740712086},
        {0.24202503132276859, 0.68052418279930837}, {-0.55884089822256322, 0.77748687164663699},
        {0.66202478402608222, 1.0089805112356931}, {0.64574249700355302, 0.49661375361160642}
    };
    int slot = i < 8 ? i : i == 12 ? 8 : i == 14 ? 9 : i == 20 ? 10 : i == 24 ? 11 : -1;
    if (slot >= 0)
        for (int j = 0; j < 2; ++j) assert(fabs(x[j] - expected[slot][j]) < 1e-12);
    return (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_isres_unconstrained(void)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ISRES, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 7) > 0);
    assert(nlopt_set_maxeval(opt, 25) > 0);
    assert(nlopt_set_min_objective(opt, trace_isres_unconstrained, &calls) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(calls == 25);
    assert(fabs(value - 0.0029040256245839425) < 1e-12);
    nlopt_destroy(opt);
}

static double trace_isres_fixed(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 3 && x[1] == 3.0);
    const double compact[] = { x[0], x[2] };
    return trace_isres(2, compact, gradient, data);
}

static double isres_fixed_inequality(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 3 && x[1] == 3.0);
    const double compact[] = { x[0], x[2] };
    return trace_isres_inequality(2, compact, gradient, data);
}

static double isres_fixed_equality(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 3 && x[1] == 3.0);
    const double compact[] = { x[0], x[2] };
    return trace_isres_equality(2, compact, gradient, data);
}

static void check_isres_fixed(void)
{
    const double lower[] = { -1.0, 3.0, 0.0 }, upper[] = { 1.0, 3.0, 2.0 };
    double x[] = { 0.8, 3.0, 1.8 }, value;
    struct isres_trace_data trace = { 0, 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ISRES, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 14) > 0);
    assert(nlopt_set_maxeval(opt, 42) > 0);
    assert(nlopt_set_min_objective(opt, trace_isres_fixed, &trace) > 0);
    assert(nlopt_add_inequality_constraint(opt, isres_fixed_inequality, NULL, 0.05) > 0);
    assert(nlopt_add_equality_constraint(opt, isres_fixed_equality, NULL, 0.05) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 42);
    assert(fabs(value - 0.53072524166200252) < 1e-12);
    nlopt_destroy(opt);
}

static void check_isres_tolerance(int scenario)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ISRES, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 14) > 0);
    assert(nlopt_set_maxeval(opt, scenario == 6 ? 11 : scenario == 7 ? 34 : 1000) > 0);
    assert(nlopt_set_min_objective(opt, crs_tolerance_objective, &calls) > 0);
    assert(nlopt_add_inequality_constraint(opt, trace_isres_inequality, NULL, 0.05) > 0);
    assert(nlopt_add_equality_constraint(opt, trace_isres_equality, NULL, 0.05) > 0);
    if (scenario == 0 || scenario == 6) assert(nlopt_set_ftol_abs(opt, 0.1) > 0);
    if (scenario == 1) assert(nlopt_set_ftol_rel(opt, 0.5) > 0);
    if (scenario == 2 || scenario == 7) assert(nlopt_set_xtol_abs1(opt, 0.1) > 0);
    if (scenario == 3) assert(nlopt_set_xtol_rel(opt, 0.5) > 0);
    if (scenario == 4) {
        const double tolerances[] = { 0.2, 0.05 };
        assert(nlopt_set_xtol_abs(opt, tolerances) > 0);
    }
    if (scenario == 5) {
        const double weights[] = { 0.1, 10.0 };
        assert(nlopt_set_x_weights(opt, weights) > 0);
        assert(nlopt_set_xtol_rel(opt, 0.2) > 0);
    }
    static const int expected_calls[] = { 11, 3, 34, 34, 34, 34, 11, 34 };
    const double expected_x = scenario == 0 || scenario == 6 ? 0.22370578944475894 :
        scenario == 1 ? -0.68796271911512696 : 0.30839405450775248;
    const double expected_y = scenario == 0 || scenario == 6 ? 0.27898772130408367 :
        scenario == 1 ? 0.31198904067240529 : 0.2840769419674784;
    const double expected_value = scenario == 0 || scenario == 6 ? 1.5323159808913829 :
        scenario == 1 ? 2.2401353042132905 : 1.5307252416620025;
    assert(nlopt_optimize(opt, x, &value) ==
           (scenario < 2 || scenario == 6 ? NLOPT_FTOL_REACHED : NLOPT_XTOL_REACHED));
    assert(calls == expected_calls[scenario]);
    assert(fabs(x[0] - expected_x) < 1e-12);
    assert(fabs(x[1] - expected_y) < 1e-12);
    assert(fabs(value - expected_value) < 1e-12);
    nlopt_destroy(opt);
}

static double isres_constant_objective(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 1 && x != NULL && gradient == NULL);
    ++*calls;
    return 0.0;
}

static double isres_constant_constraint(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 1 && x != NULL && gradient == NULL);
    return *(const double *)data;
}

static void check_isres_constraint_tolerances(int feasible)
{
    const double lower[] = { -1.0 }, upper[] = { 1.0 };
    double inequality = 0.2, equality = 0.1;
    double x[] = { 0.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ISRES, 1);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_set_stopval(opt, 1.0) > 0);
    assert(nlopt_set_min_objective(opt, isres_constant_objective, &calls) > 0);
    assert(nlopt_add_inequality_constraint(opt, isres_constant_constraint, &inequality, 0.25) > 0);
    assert(nlopt_add_inequality_constraint(opt, isres_constant_constraint, &inequality,
                                            feasible ? 0.25 : 0.1) > 0);
    assert(nlopt_add_equality_constraint(opt, isres_constant_constraint, &equality, 0.2) > 0);
    assert(nlopt_optimize(opt, x, &value) ==
           (feasible ? NLOPT_STOPVAL_REACHED : NLOPT_MAXEVAL_REACHED));
    assert(calls == 1 && value == 0.0);
    nlopt_destroy(opt);
}

static void check_isres_fixed_weights(void)
{
    const double lower[] = { -1.0, 3.0, 0.0 }, upper[] = { 1.0, 3.0, 2.0 };
    const double weights[] = { 0.1, 10.0, 0.2 };
    double x[] = { 0.8, 3.0, 1.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_ISRES, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 14) > 0);
    assert(nlopt_set_maxeval(opt, 1000) > 0);
    assert(nlopt_set_xtol_rel(opt, 0.2) > 0);
    assert(nlopt_set_x_weights(opt, weights) > 0);
    assert(nlopt_set_min_objective(opt, crs_fixed_tolerance_objective, &calls) > 0);
    assert(nlopt_add_inequality_constraint(opt, isres_fixed_inequality, NULL, 0.05) > 0);
    assert(nlopt_add_equality_constraint(opt, isres_fixed_equality, NULL, 0.05) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_XTOL_REACHED);
    assert(calls == 34);
    assert(fabs(value - 1.5307252416620025) < 1e-12);
    nlopt_destroy(opt);
}

struct mlsl_trace {
    int calls;
    double points[80][2];
};

static double trace_mlsl(unsigned n, const double *x, double *gradient, void *data)
{
    struct mlsl_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    assert(trace->calls < 80);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    return (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7);
}

static void check_mlsl_trace(nlopt_algorithm algorithm, unsigned long seed)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct mlsl_trace trace = { 0 };
    const int indices[] = { 0, 1, 2, 5, 8, 31, 35, 79 };
    const double points42[][2] = {
        {0.8, 1.8}, {-0.25091976230527502, 1.9014286128198323},
        {0.46398788362281018, 1.1973169683940732},
        {0.46398788362281018, 1.1973169683940732},
        {0.96398788362281018, 0.6973169683940732},
        {0.18354659944312268, 0.7038782476909482},
        {-0.21990679778781741, 0.54598082117670921},
        {0.20643262848412525, 0.71091076107891538}
    };
    const double points19[][2] = {
        {0.8, 1.8}, {-0.80493279650109684, 1.5224994333497126},
        {-0.50612405366734592, 0.27626337495263908},
        {-0.50612405366734592, 0.27626337495263908},
        {0.2346898658316352, 0.48346090616711845},
        {0.965483829088428, 1.2713214695937052},
        {-0.56815348790563935, 1.0980548641685592},
        {-0.97931220977950861, 1.9886096445158847}
    };
    const double (*expected)[2] = seed == 42UL ? points42 : points19;
    const double expected_x = seed == 42UL ? 0.18354659944312268 : 0.20950472464749625;
    const double expected_y = seed == 42UL ? 0.7038782476909482 : 0.70023171198666134;
    const double expected_value = seed == 42UL ? 0.00031583680534208735 : 0.000090500861959010289;
    nlopt_srand(seed);
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local = nlopt_create(NLOPT_LN_NELDERMEAD, 2);
    assert(opt != NULL && local != NULL);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 80) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 80);
    for (unsigned i = 0; i < sizeof(indices) / sizeof(indices[0]); ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace.points[indices[i]][j] - expected[i][j]) < 1e-12);
    assert(fabs(x[0] - expected_x) < 1e-12);
    assert(fabs(x[1] - expected_y) < 1e-12);
    assert(fabs(value - expected_value) < 1e-12);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static double trace_mlsl_flat(unsigned n, const double *x, double *gradient, void *data)
{
    struct mlsl_trace *trace = data;
    assert(n == 2 && gradient == NULL && trace->calls < 80);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    return 1.0;
}

static void check_mlsl_flat(void)
{
    const double lower[] = { -1.0, -1.0 }, upper[] = { 1.0, 1.0 };
    double x[] = { 0.0, 0.0 }, value;
    struct mlsl_trace trace = { 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_MLSL, 2);
    nlopt_opt local = nlopt_create(NLOPT_LN_NELDERMEAD, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 20) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl_flat, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 20 && value == 1.0);
    assert(fabs(x[0] - -0.88383277566360108) < 1e-12);
    assert(fabs(x[1] - 0.73235229154987036) < 1e-12);
    for (int i = 0; i < 2; ++i) {
        assert(trace.points[5][i] == trace.points[4][i]);
        assert(trace.points[16][i] == trace.points[3][i]);
    }
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static double trace_mlsl_fixed(unsigned n, const double *x, double *gradient, void *data)
{
    assert(n == 3 && x[1] == 2.0 && gradient == NULL);
    double free_x[] = { x[0], x[2] };
    return trace_mlsl(2, free_x, gradient, data);
}

static void check_mlsl_fixed(void)
{
    const double lower[] = { -1.0, 2.0, 0.0 }, upper[] = { 1.0, 2.0, 2.0 };
    double x[] = { 0.8, 2.0, 1.8 }, value;
    struct mlsl_trace trace = { 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_MLSL, 3);
    nlopt_opt local = nlopt_create(NLOPT_LN_NELDERMEAD, 3);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 80) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl_fixed, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 80);
    assert(x[1] == 2.0);
    assert(fabs(x[0] - 0.19863303895071382) < 1e-12);
    assert(fabs(x[2] - 0.69631114991661303) < 1e-12);
    assert(fabs(value - 0.000042691427323376867) < 1e-12);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static void check_mlsl_population(void)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct mlsl_trace trace = { 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_MLSL, 2);
    nlopt_opt local = nlopt_create(NLOPT_LN_NELDERMEAD, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 1) > 0);
    assert(nlopt_set_maxeval(opt, 15) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 15);
    assert(fabs(trace.points[1][0] - -0.25091976230527502) < 1e-12);
    assert(trace.points[2][0] == 0.8 && trace.points[2][1] == 1.8);
    assert(fabs(x[0] - 0.80000000000000027) < 1e-12);
    assert(fabs(x[1] - 0.52500000000000102) < 1e-12);
    assert(fabs(value - 0.45187499999999925) < 1e-12);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static double trace_mlsl_1d(unsigned n, const double *x, double *gradient, void *data)
{
    int *calls = data;
    assert(n == 1 && gradient == NULL);
    ++*calls;
    return (x[0] - 0.2) * (x[0] - 0.2);
}

static void check_mlsl_1d(void)
{
    const double lower[] = { -1.0 }, upper[] = { 1.0 };
    double x[] = { 0.8 }, value;
    int calls = 0;
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(NLOPT_GN_MLSL, 1);
    nlopt_opt local = nlopt_create(NLOPT_LN_NELDERMEAD, 1);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 35) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl_1d, &calls) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && calls == 35);
    assert(fabs(x[0] - 0.19836288362281018) < 1e-12);
    assert(fabs(value - 2.6801500324631502e-6) < 1e-12);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static void check_mlsl_subplex(unsigned long seed)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct mlsl_trace trace = { 0 };
    nlopt_srand(seed);
    nlopt_opt opt = nlopt_create(NLOPT_GN_MLSL, 2);
    nlopt_opt local = nlopt_create(NLOPT_LN_SBPLX, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 80) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    const int indices[] = { 5, 25, 26, 50, 51, 67, 79 };
    const double points[][2] = {
        {0.46398788362281018, 1.1973169683940732},
        {0.15637069612281018, 0.7109888433940732},
        {0.15637069612281018, 0.5859888433940732},
        {0.20242172151343518, 0.7014063238628232},
        {-0.68796271911512696, 0.31198904067240529},
        {0.24449243665412251, 0.72878689969569665},
        {0.19832676472633126, 0.6931397143844944}
    };
    assert(seed == 42UL && status == NLOPT_MAXEVAL_REACHED && trace.calls == 80);
    for (unsigned i = 0; i < sizeof(indices) / sizeof(indices[0]); ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace.points[indices[i]][j] - points[i][j]) < 1e-12);
    assert(fabs(x[0] - 0.20242172151343518) < 1e-12);
    assert(fabs(x[1] - 0.7014063238628232) < 1e-12);
    assert(fabs(value - 1.179797551007301e-5) < 1e-12);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static void check_mlsl_sobol(nlopt_algorithm algorithm, nlopt_algorithm local_algorithm)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct mlsl_trace trace = { 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local = nlopt_create(local_algorithm, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 80) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    const int nelder_indices[] = { 1, 4, 5, 27, 32, 44, 79 };
    const double nelder_points[][2] = {
        {0.1875, 1.9375}, {-0.0625, 0.1875}, {0.6875, 0.4375},
        {0.19300079345703125, 0.6960906982421875}, {0.9375, 1.1875},
        {-0.4375, 0.5625}, {0.71875, 1.90625}
    };
    const int subplex_indices[] = { 1, 4, 5, 20, 52, 53, 79 };
    const double subplex_points[][2] = {
        {0.1875, 1.9375}, {-0.0625, 0.1875}, {0.6875, 0.4375},
        {0.156494140625, 0.67333984375},
        {0.20012474060058594, 0.69889450073242188},
        {0.9375, 1.1875}, {0.1298828125, 0.71240234375}
    };
    int nelder = local_algorithm == NLOPT_LN_NELDERMEAD;
    const int *indices = nelder ? nelder_indices : subplex_indices;
    const double (*points)[2] = nelder ? nelder_points : subplex_points;
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 80);
    for (unsigned i = 0; i < sizeof(nelder_indices) / sizeof(nelder_indices[0]); ++i)
        for (int j = 0; j < 2; ++j)
            assert(fabs(trace.points[indices[i]][j] - points[i][j]) < 1e-12);
    assert(fabs(x[0] - (nelder ? 0.19300079345703125 : 0.20012474060058594)) < 1e-12);
    assert(fabs(x[1] - (nelder ? 0.6960906982421875 : 0.69889450073242188)) < 1e-12);
    assert(fabs(value - (nelder ? 0.000094836812932043375 : 0.0000036819461092815556)) < 1e-12);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static void check_mlsl_all_fixed(nlopt_algorithm algorithm)
{
    const double bound[] = { 0.0, 0.0 };
    double x[] = { 0.0, 0.0 }, value;
    struct mlsl_trace trace = { 0 };
    nlopt_srand(42UL);
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local = nlopt_create(NLOPT_LN_NELDERMEAD, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, bound) > 0);
    assert(nlopt_set_upper_bounds(opt, bound) > 0);
    assert(nlopt_set_maxeval(opt, 8) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl_flat, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 8);
    assert(nlopt_get_numevals(opt) == 8 && value == 1.0);
    assert(x[0] == 0.0 && x[1] == 0.0);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static void check_mlsl_sobol_population(void)
{
    const double lower[] = { -1.0, 0.0 }, upper[] = { 1.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct mlsl_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_GN_MLSL_LDS, 2);
    nlopt_opt local = nlopt_create(NLOPT_LN_NELDERMEAD, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_population(opt, 20) > 0);
    assert(nlopt_set_maxeval(opt, 3) > 0);
    assert(nlopt_set_min_objective(opt, trace_mlsl, &trace) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 3);
    assert(trace.points[1][0] == 0.09375 && trace.points[1][1] == 1.53125);
    assert(trace.points[2][0] == 0.59375 && trace.points[2][1] == 0.03125);
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

struct auglag_trace {
    int calls;
    double inequality_bound;
    double points[200][2];
};

static double trace_auglag(unsigned n, const double *x, double *gradient, void *data)
{
    struct auglag_trace *trace = data;
    assert(n == 2 && gradient == NULL && trace->calls < 200);
    trace->points[trace->calls][0] = x[0];
    trace->points[trace->calls][1] = x[1];
    ++trace->calls;
    return (x[0] - 1.0) * (x[0] - 1.0) +
           (x[1] - 0.25) * (x[1] - 0.25);
}

static double trace_auglag_equality(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient == NULL);
    return x[1] - 0.25;
}

static double trace_auglag_inequality(unsigned n, const double *x, double *gradient, void *data)
{
    struct auglag_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    return trace->inequality_bound - x[0];
}

static void check_auglag_trace(nlopt_algorithm algorithm, nlopt_algorithm local_algorithm,
                               int budget, int scenario)
{
    double lower[] = { -2.0, -2.0 }, upper[] = { 2.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct auglag_trace trace = { .inequality_bound = scenario == 1 ? 1.4 : 0.4 };
    if (scenario == 4) lower[0] = upper[0] = 0.8;
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local = nlopt_create(local_algorithm, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, budget) > 0);
    assert(nlopt_set_min_objective(opt, trace_auglag, &trace) > 0);
    if (scenario < 2 || scenario == 4) {
        assert(nlopt_add_equality_constraint(opt, trace_auglag_equality, NULL, 1e-8) > 0);
        assert(nlopt_add_inequality_constraint(opt, trace_auglag_inequality, &trace, 1e-8) > 0);
    }
    if (scenario == 3) assert(nlopt_set_stopval(opt, 3.0) > 0);
    int status = nlopt_optimize(opt, x, &value);
    if (scenario == 4) {
        assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 81);
        assert(nlopt_get_numevals(opt) == 81);
        assert(x[0] == 0.8 && fabs(x[1] - 0.253125) < 1e-12);
        assert(fabs(value - 0.040009765625) < 1e-12);
        assert(trace.points[10][0] == 0.8 && fabs(trace.points[10][1]) < 1e-12);
        nlopt_destroy(local);
        nlopt_destroy(opt);
        return;
    }
    int subplex = local_algorithm == NLOPT_LN_SBPLX;
    int calls = scenario == 3 ? 2 : scenario == 2 ? 36 : budget == 1 ? 35 : 81;
    double expected_x = scenario == 3 ? 0.8 : scenario == 2 ? 1.0143516540527344 :
                        scenario == 1 ? 1.3623517193355692 :
                        subplex ? 0.99992771148681614 : 1.0054058074951171;
    double expected_y = scenario == 3 ? 1.8 : scenario == 2 ? 0.25540895462036317 :
                        scenario == 1 ? 0.27006855010986441 :
                        subplex ? 0.25384429693222171 : 0.26886856555938843;
    double expected_value = scenario == 3 ? 2.4425 : scenario == 2 ? 0.00023522676413451638 :
                            scenario == 1 ? 0.13170151520895526 :
                            subplex ? 0.00001478384453222761 : 0.00038524552094320333;
    assert(status == (scenario == 3 ? NLOPT_STOPVAL_REACHED :
                      scenario == 2 ? NLOPT_FTOL_REACHED : NLOPT_MAXEVAL_REACHED));
    assert(trace.calls == calls && nlopt_get_numevals(opt) == calls);
    assert(fabs(x[0] - expected_x) < 1e-12 && fabs(x[1] - expected_y) < 1e-12);
    assert(fabs(value - expected_value) < 1e-12);
    if (scenario == 0) {
        int index = subplex ? 47 : 33;
        double checkpoint_x = subplex ? 0.99992771148681614 : 1.0054058074951171;
        double checkpoint_y = subplex ? 0.25384429693222171 : 0.26886856555938843;
        assert(fabs(trace.points[index][0] - checkpoint_x) < 1e-12);
        assert(fabs(trace.points[index][1] - checkpoint_y) < 1e-12);
    } else if (scenario == 1) {
        assert(fabs(trace.points[46][0] - 1.4152888745069501) < 1e-12);
        assert(fabs(trace.points[46][1] - 0.26333942413330191) < 1e-12);
    } else if (scenario == 2) {
        assert(fabs(trace.points[32][0] - expected_x) < 1e-12);
        assert(fabs(trace.points[32][1] - expected_y) < 1e-12);
    }
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static void check_auglag_eq(nlopt_algorithm algorithm, nlopt_algorithm local_algorithm, int inequality)
{
    const double lower[] = { -2.0, -2.0 }, upper[] = { 2.0, 2.0 };
    double x[] = { 0.8, 1.8 }, value;
    struct auglag_trace trace = { .inequality_bound = 0.4 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local = nlopt_create(local_algorithm, 2);
    assert(opt && local);
    assert(nlopt_set_xtol_rel(local, 0.05) > 0);
    assert(nlopt_set_local_optimizer(opt, local) > 0);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_maxeval(opt, 80) > 0);
    assert(nlopt_set_min_objective(opt, trace_auglag, &trace) > 0);
    assert(nlopt_add_equality_constraint(opt, trace_auglag_equality, NULL, 1e-8) > 0);
    if (inequality)
        assert(nlopt_add_inequality_constraint(opt, trace_auglag_inequality, &trace, 1e-8) > 0);
    int status = nlopt_optimize(opt, x, &value);
    if (inequality) {
        assert(status == NLOPT_INVALID_ARGS && trace.calls == 0);
    } else {
        int subplex = local_algorithm == NLOPT_LN_SBPLX;
        double expected_x = subplex ? 0.99992771148681614 : 1.0054058074951171;
        double expected_y = subplex ? 0.25384429693222171 : 0.26886856555938843;
        double expected_value = subplex ? 0.00001478384453222761 : 0.00038524552094320333;
        assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 81);
        assert(nlopt_get_numevals(opt) == 81);
        assert(fabs(x[0] - expected_x) < 1e-12 && fabs(x[1] - expected_y) < 1e-12);
        assert(fabs(value - expected_value) < 1e-12);
    }
    nlopt_destroy(local);
    nlopt_destroy(opt);
}

static void check_unscaled_direct(nlopt_algorithm algorithm)
{
    const double lower[] = { -9.0, -1.0 };
    const double upper[] = { 9.0, 1.0 };
    double x[] = { 0.0, 0.0 };
    double value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 5) > 0);
    assert(nlopt_optimize(opt, x, &value) > 0);
    assert(trace.calls >= 5);
    assert(trace.points[0][0] == 0.0 && trace.points[0][1] == 0.0);
    assert(fabs(fabs(trace.points[1][0]) - 6.0) < 1e-12);
    assert(fabs(fabs(trace.points[2][0]) - 6.0) < 1e-12);
    assert(fabs(trace.points[1][0] + trace.points[2][0]) < 1e-12);
    assert(trace.points[1][1] == 0.0 && trace.points[2][1] == 0.0);
    assert(trace.points[3][1] == 0.0 && fabs(trace.points[3][0]) > 1.9);
    nlopt_destroy(opt);
}

static void check_random_direct_l(void)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    int saw_x = 0, saw_y = 0;
    for (unsigned seed = 0; seed < 16; ++seed) {
        double x[] = { 0.0, 0.0 };
        double value;
        struct direct_trace trace = { 0 };
        nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT_L_RAND, 2);
        assert(opt != NULL);
        nlopt_srand(seed);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
        assert(nlopt_set_maxeval(opt, 3) > 0);
        assert(nlopt_optimize(opt, x, &value) > 0);
        assert(trace.calls >= 3);
        assert(trace.points[0][0] == 0.0 && trace.points[0][1] == 0.0);
        assert(fabs(trace.points[1][0] + trace.points[2][0]) < 1e-12);
        assert(fabs(trace.points[1][1] + trace.points[2][1]) < 1e-12);
        assert((trace.points[1][0] == 0.0) != (trace.points[1][1] == 0.0));
        saw_x |= trace.points[1][0] != 0.0;
        saw_y |= trace.points[1][1] != 0.0;
        nlopt_destroy(opt);
    }
    assert(saw_x && saw_y);
}

static void check_pinned_noscal_variants(void)
{
    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    if (major != 2 || minor != 11 || patch != 0)
        return;
    const nlopt_algorithm algorithms[] = {
        NLOPT_GN_DIRECT_NOSCAL, NLOPT_GN_DIRECT_L_NOSCAL,
        NLOPT_GN_DIRECT_L_RAND_NOSCAL
    };
    const double lower[] = { -1.0, -0.97 };
    const double upper[] = { 1.0, 0.97 };
    struct direct_trace traces[3] = { 0 };
    for (int i = 0; i < 3; ++i) {
        double x[] = { 0.0, 0.0 };
        double value;
        nlopt_opt opt = nlopt_create(algorithms[i], 2);
        assert(opt != NULL);
        nlopt_srand(19);
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
        assert(nlopt_set_min_objective(opt, trace_direct, &traces[i]) > 0);
        assert(nlopt_set_maxeval(opt, 5) > 0);
        assert(nlopt_optimize(opt, x, &value) > 0);
        assert(traces[i].calls >= 5);
        nlopt_destroy(opt);
    }
    for (int i = 1; i < 3; ++i) {
        for (int j = 0; j < 5; ++j) {
            assert(traces[i].points[j][0] == traces[0].points[j][0]);
            assert(traces[i].points[j][1] == traces[0].points[j][1]);
        }
    }
}

static void check_crs_initialization(void)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.25, 0.5 };
    double value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_GN_CRS2_LM, 2);
    assert(opt != NULL);
    nlopt_srand(42);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_set_population(opt, 3) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 1);
    assert(trace.points[0][0] == 0.25 && trace.points[0][1] == 0.5);
    trace.calls = 0;
    assert(nlopt_set_population(opt, 2) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_INVALID_ARGS);
    assert(trace.calls == 0);
    nlopt_destroy(opt);
}

static void check_mlsl_initialization(nlopt_algorithm algorithm,
                                      nlopt_algorithm local_algorithm)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.25, 0.5 };
    double value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local_opt = nlopt_create(local_algorithm, 2);
    assert(opt != NULL && local_opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_set_local_optimizer(opt, local_opt) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 1);
    assert(trace.points[0][0] == 0.25 && trace.points[0][1] == 0.5);
    nlopt_destroy(local_opt);
    nlopt_destroy(opt);
}

static void check_local_initialization(nlopt_algorithm algorithm)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.25, 0.5 };
    double value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 1);
    assert(trace.points[0][0] == 0.25 && trace.points[0][1] == 0.5);
    nlopt_destroy(opt);
}

static void check_unbounded_newuoa_initialization(void)
{
    double x[] = { 0.25, 0.5 };
    double value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_LN_NEWUOA, 2);
    assert(opt != NULL);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 1);
    assert(trace.points[0][0] == 0.25 && trace.points[0][1] == 0.5);
    nlopt_destroy(opt);
}

static double trace_constraint(unsigned n, const double *x, double *gradient,
                               void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    ++*calls;
    return x[0] + x[1] - 1.0;
}

static void check_constrained_initialization(nlopt_algorithm algorithm)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.25, 0.5 };
    double value;
    int equality_calls = 0, inequality_calls = 0;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_add_equality_constraint(opt, trace_constraint,
                                         &equality_calls, 1e-6) > 0);
    assert(nlopt_add_inequality_constraint(opt, trace_constraint,
                                           &inequality_calls, 1e-6) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 1);
    assert(equality_calls == 1 && inequality_calls == 1);
    assert(trace.points[0][0] == 0.25 && trace.points[0][1] == 0.5);
    nlopt_destroy(opt);
}

static void check_original_direct_inequality(nlopt_algorithm algorithm)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.25, 0.5 };
    double value;
    int inequality_calls = 0;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_add_inequality_constraint(opt, trace_constraint,
                                           &inequality_calls, 0.0) > 0);
    assert(nlopt_set_maxeval(opt, 5) > 0);
    assert(nlopt_optimize(opt, x, &value) > 0);
    assert(trace.calls >= 5);
    assert(inequality_calls == trace.calls);
    assert(trace.points[0][0] == 0.0 && trace.points[0][1] == 0.0);
    assert(x[0] + x[1] <= 1.0);
    nlopt_destroy(opt);
}

struct infeasible_direct_trace {
    nlopt_opt opt;
    int calls;
    double points[7][2];
};

static double trace_infeasible_direct(unsigned n, const double *x,
                                      double *gradient, void *data)
{
    struct infeasible_direct_trace *trace = data;
    assert(n == 2 && gradient == NULL && trace->calls < 7);
    memcpy(trace->points[trace->calls], x, 2 * sizeof(double));
    if (++trace->calls == 7)
        assert(nlopt_force_stop(trace->opt) > 0);
    return 0.0;
}

static double always_infeasible(unsigned n, const double *x, double *gradient,
                                void *data)
{
    (void)n; (void)x; (void)gradient; (void)data;
    return 1.0;
}

static void check_original_direct_infeasible_selection(nlopt_algorithm algorithm)
{
    const double lower[] = { 0.0, 0.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 };
    double value;
    struct infeasible_direct_trace trace = { 0 };
    trace.opt = nlopt_create(algorithm, 2);
    assert(trace.opt != NULL);
    assert(nlopt_set_lower_bounds(trace.opt, lower) > 0);
    assert(nlopt_set_upper_bounds(trace.opt, upper) > 0);
    assert(nlopt_set_min_objective(trace.opt, trace_infeasible_direct, &trace) > 0);
    assert(nlopt_add_inequality_constraint(trace.opt, always_infeasible, NULL, 0.0) > 0);
    assert(nlopt_set_maxeval(trace.opt, 7) > 0);
    assert(nlopt_optimize(trace.opt, x, &value) == NLOPT_FORCED_STOP);
    assert(trace.calls == 7);
    for (int i = 5; i < 7; ++i) {
        assert(fabs(fabs(trace.points[i][0] - 0.5) - 1.0 / 3.0) < 1e-12);
        assert(fabs(fabs(trace.points[i][1] - 0.5) - 1.0 / 3.0) < 1e-12);
    }
    nlopt_destroy(trace.opt);
}

static const double simplex_rosenbrock[][2] = {
    {-1.2, 1.0}, {-0.7, 1.0}, {-1.2, 1.25}, {-1.7, 1.25},
    {-0.95, 1.0625}, {-0.95, 1.3125}, {-1.0125, 1.234375},
    {-0.7625, 1.046875}, {-1.090625, 1.19921875}, {-1.028125, 1.02734375},
    {-1.0359375, 0.923828125}, {-1.16875, 1.1640625},
    {-1.0046875, 1.087890625}, {-1.1140625, 1.138671875},
    {-1.03203125, 1.1005859375}, {-0.96953125, 0.9287109375},
    {-0.908984375, 0.79345703125}, {-0.905078125, 0.72021484375},
    {-1.00029296875, 1.0054931640625}, {-0.88115234375, 0.7716064453125}
};

static const double simplex_bounded[][2] = {
    {0.98, 0.02}, {0.48, 0.02}, {0.98, 0.52}, {1.0, 0.52},
    {1.0, 1.0}, {0.995, 0.77}, {0.975, 0.77}, {0.9625, 0.895},
    {0.99, 1.0}, {0.9825, 0.645}, {0.9625, 0.645}, {0.94625, 0.5825},
    {0.955, 0.77}, {0.94125, 0.8325}, {0.9425, 0.645}
};

static const double simplex_plateau[][2] = {
    {0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, -1.0},
    {0.75, 0.5}, {0.5, 0.0}, {0.5, 0.5}, {0.0, -0.5},
    {0.375, 0.25}, {0.25, 0.0}, {0.25, 0.25}, {0.0, -0.25},
    {0.1875, 0.125}, {0.125, 0.0}, {0.125, 0.125}
};

struct simplex_trace {
    const double (*expected)[2];
    int calls;
    int limit;
    int scenario;
};

static double trace_simplex(unsigned n, const double *x, double *gradient,
                            void *data)
{
    struct simplex_trace *trace = data;
    assert(n == 2 && gradient == NULL && trace->calls < trace->limit);
    for (unsigned i = 0; i < n; ++i)
        assert(fabs(x[i] - trace->expected[trace->calls][i]) < 1e-12);
    ++trace->calls;
    if (trace->scenario == 0) {
        const double a = 1.0 - x[0], b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    }
    if (trace->scenario == 1) {
        const double a = x[0] - 0.8, b = x[1] - 0.7;
        return a * a + b * b;
    }
    return 1.0;
}

static void check_nlopt_simplex_trace(int scenario)
{
    double x[] = { -1.2, 1.0 }, step[] = { 0.5, 0.25 }, value;
    struct simplex_trace trace = { simplex_rosenbrock, 0, 20, scenario };
    nlopt_opt opt = nlopt_create(NLOPT_LN_NELDERMEAD, 2);
    assert(opt != NULL);
    if (scenario == 1) {
        const double lower[] = { 0.0, 0.0 }, upper[] = { 1.0, 1.0 };
        x[0] = 0.98; x[1] = 0.02; step[0] = step[1] = 0.5;
        trace.expected = simplex_bounded; trace.limit = 15;
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
    } else if (scenario == 2) {
        x[0] = x[1] = 0.0; step[0] = step[1] = 1.0;
        trace.expected = simplex_plateau; trace.limit = 15;
    }
    assert(nlopt_set_min_objective(opt, trace_simplex, &trace) > 0);
    assert(nlopt_set_initial_step(opt, step) > 0);
    assert(nlopt_set_maxeval(opt, trace.limit) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == trace.limit);
    nlopt_destroy(opt);
}

static double simplex_tolerance_objective(unsigned n, const double *x,
                                          double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    ++*calls;
    const double a = 1.0 - x[0], b = x[1] - x[0] * x[0];
    return a * a + 100.0 * b * b;
}

static void check_nlopt_simplex_tolerance(nlopt_algorithm algorithm, int scenario)
{
    static const int expected_calls[] = { 46, 13, 13, 9, 54, 7 };
    static const double expected_x[][2] = {
        { -0.42791290283203121, 0.20305442810058594 },
        { -1.028125, 1.02734375 }, { -1.028125, 1.02734375 },
        { -1.090625, 1.19921875 },
        { -0.30008049011230464, 0.065962314605712891 },
        { -0.95, 1.0625 }
    };
    static const double expected_value[] = {
        2.0787154636034644, 4.2014837741851805,
        4.2014837741851805, 4.380230569839478,
        1.7482227526424186, 6.362500000000001
    };
    static const int subplex_calls[] = { 107, 156, 156, 156, 156, 156 };
    static const double subplex_x[][2] = {
        { 0.69962540021532438, 0.49036990212752674 },
        { 0.9513684784471359, 0.90469782161071155 }
    };
    static const double subplex_value[] = {
        0.09030485982825634, 0.0023813594330184397
    };
    double x[] = { -1.2, 1.0 }, step[] = { 0.5, 0.25 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_min_objective(opt, simplex_tolerance_objective, &calls) > 0);
    assert(nlopt_set_initial_step(opt, step) > 0);
    assert(nlopt_set_maxeval(opt, 2000) > 0);
    if (scenario == 0) assert(nlopt_set_ftol_abs(opt, 0.1) > 0);
    if (scenario == 1) assert(nlopt_set_ftol_rel(opt, 0.1) > 0);
    if (scenario == 2) assert(nlopt_set_xtol_abs1(opt, 0.1) > 0);
    if (scenario == 3) assert(nlopt_set_xtol_rel(opt, 0.1) > 0);
    if (scenario == 4) {
        const double tolerances[] = { 0.05, 0.1 };
        assert(nlopt_set_xtol_abs(opt, tolerances) > 0);
    }
    if (scenario == 5) {
        const double weights[] = { 0.0, 1.0 };
        assert(nlopt_set_x_weights(opt, weights) > 0);
        assert(nlopt_set_xtol_rel(opt, 0.1) > 0);
    }
    assert(nlopt_optimize(opt, x, &value) ==
           (scenario < 2 ? NLOPT_FTOL_REACHED : NLOPT_XTOL_REACHED));
    if (algorithm == NLOPT_LN_SBPLX) {
        int index = scenario == 0 ? 0 : 1;
        assert(calls == subplex_calls[scenario]);
        assert(fabs(x[0] - subplex_x[index][0]) < 1e-12);
        assert(fabs(x[1] - subplex_x[index][1]) < 1e-12);
        assert(fabs(value - subplex_value[index]) < 1e-12);
    } else {
        assert(calls == expected_calls[scenario]);
        assert(fabs(x[0] - expected_x[scenario][0]) < 1e-12);
        assert(fabs(x[1] - expected_x[scenario][1]) < 1e-12);
        assert(fabs(value - expected_value[scenario]) < 1e-12);
    }
    nlopt_destroy(opt);
}

static double simplex_fixed_weight_objective(unsigned n, const double *x,
                                             double *gradient, void *data)
{
    int *calls = data;
    assert(n == 3 && gradient == NULL && x[0] == 3.0);
    ++*calls;
    const double a = 1.0 - x[1], b = x[2] - x[1] * x[1];
    return a * a + 100.0 * b * b;
}

static void check_nlopt_simplex_fixed_weights(nlopt_algorithm algorithm)
{
    const double lower[] = { 3.0, -HUGE_VAL, -HUGE_VAL };
    const double upper[] = { 3.0, HUGE_VAL, HUGE_VAL };
    const double weights[] = { 0.0, 1.0, 1.0 };
    const double step[] = { 1.0, 0.5, 0.25 };
    double x[] = { 3.0, -1.2, 1.0 }, value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(algorithm, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, simplex_fixed_weight_objective, &calls) > 0);
    assert(nlopt_set_initial_step(opt, step) > 0);
    assert(nlopt_set_x_weights(opt, weights) > 0);
    assert(nlopt_set_xtol_rel(opt, algorithm == NLOPT_LN_SBPLX ? 0.15 : 0.1) > 0);
    assert(nlopt_set_maxeval(opt, 2000) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_XTOL_REACHED);
    if (algorithm == NLOPT_LN_SBPLX) {
        assert(calls == 156);
        assert(fabs(x[1] - 0.9513684784471359) < 1e-12);
        assert(fabs(x[2] - 0.90469782161071155) < 1e-12);
        assert(fabs(value - 0.0023813594330184397) < 1e-12);
    } else {
        assert(calls == 7);
    }
    nlopt_destroy(opt);
}

static const double subplex_rosenbrock[][2] = {
    {-1.2, 1.0}, {-0.7, 1.0}, {-1.2, 1.25}, {-1.7, 1.25},
    {-0.95, 1.0625}, {-0.95, 1.3125}, {-1.0125, 1.234375},
    {-0.7625, 1.046875}, {-1.090625, 1.19921875}, {-1.090625, 1.26171875},
    {-0.965625, 1.19921875}, {-1.215625, 1.26171875}, {-1.153125, 1.24609375},
    {-1.028125, 1.21484375}, {-1.121875, 1.23828125},
    {-1.121875, 1.17578125}, {-1.0984375, 1.240234375},
    {-1.0671875, 1.201171875}, {-1.108203125, 1.22900390625},
    {-1.100390625, 1.18798828125}, {-1.09990234375, 1.2010498046875},
    {-1.08232421875, 1.1712646484375}, {-1.069384765625, 1.14239501953125},
    {-1.060107421875, 1.14056396484375}, {-1.0402099609375, 1.110321044921875},
    {-1.0189697265625, 1.053497314453125}, {-0.98314208984375, 0.9806365966796875},
    {-0.95396728515625, 0.9485626220703125}, {-0.8968994140625, 0.818878173828125},
    {-0.825244140625, 0.67315673828125}
};

struct subplex_trace {
    int calls;
    int scenario;
};

static double trace_subplex(unsigned n, const double *x, double *gradient,
                            void *data)
{
    struct subplex_trace *trace = data;
    assert(gradient == NULL);
    ++trace->calls;
    if (trace->scenario == 0) {
        assert(n == 2 && trace->calls <= 30);
        for (unsigned i = 0; i < n; ++i)
            assert(fabs(x[i] - subplex_rosenbrock[trace->calls - 1][i]) < 1e-12);
        const double a = 1.0 - x[0], b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    }
    assert(n == 6 && trace->calls <= 35);
    if (trace->calls <= 14) {
        for (unsigned i = 2; i < n; ++i) assert(x[i] == 0.0);
    } else if (trace->calls <= 33) {
        assert(fabs(x[0] - 0.15) < 1e-12 && fabs(x[1] - 0.3) < 1e-12);
        assert(x[4] == 0.0 && x[5] == 0.0);
    } else {
        assert(fabs(x[2] - 0.4625) < 1e-12 && fabs(x[3] - 0.575) < 1e-12);
    }
    double value = 0.0;
    for (unsigned i = 0; i < n; ++i) {
        const double d = x[i] - (double)(i + 1) / 7.0;
        value += d * d;
    }
    return value;
}

static void check_nlopt_subplex_trace(int scenario)
{
    double x[] = { -1.2, 1.0, 0.0, 0.0, 0.0, 0.0 };
    double step[] = { 0.5, 0.25, 0.2, 0.2, 0.2, 0.2 }, value;
    struct subplex_trace trace = { 0, scenario };
    const unsigned n = scenario == 0 ? 2 : 6;
    const int limit = scenario == 0 ? 30 : 35;
    nlopt_opt opt = nlopt_create(NLOPT_LN_SBPLX, n);
    assert(opt != NULL);
    if (scenario == 1) {
        for (unsigned i = 0; i < n; ++i) { x[i] = 0.0; step[i] = 0.2; }
    }
    assert(nlopt_set_min_objective(opt, trace_subplex, &trace) > 0);
    assert(nlopt_set_initial_step(opt, step) > 0);
    assert(nlopt_set_maxeval(opt, limit) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == limit);
    assert(fabs(value - (scenario == 0 ? 3.3377116783991281 :
                         0.69774553571428544)) < 1e-12);
    nlopt_destroy(opt);
}

struct ags_trace {
    int first;
    int second;
    int objective;
};

static double ags_first(unsigned n, const double *x, double *gradient, void *data)
{
    struct ags_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    ++trace->first;
    return 0.3 - x[0];
}

static double ags_second(unsigned n, const double *x, double *gradient, void *data)
{
    struct ags_trace *trace = data;
    assert(n == 2 && gradient == NULL && x[0] >= 0.3);
    ++trace->second;
    return 0.4 - x[1];
}

static double ags_objective(unsigned n, const double *x, double *gradient, void *data)
{
    struct ags_trace *trace = data;
    assert(n == 2 && gradient == NULL && x[0] >= 0.3 && x[1] >= 0.4);
    ++trace->objective;
    return x[0] * x[0] + x[1] * x[1];
}

static void check_ags_indexed_constraints(void)
{
    const double lower[] = { 0.0, 0.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.5, 0.5 };
    double value;
    struct ags_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_GN_AGS, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, ags_objective, &trace) > 0);
    assert(nlopt_add_inequality_constraint(opt, ags_first, &trace, 0.0) > 0);
    assert(nlopt_add_inequality_constraint(opt, ags_second, &trace, 0.0) > 0);
    assert(nlopt_set_stopval(opt, 0.28) > 0);
    assert(nlopt_set_maxeval(opt, 1500) > 0);
    assert(nlopt_optimize(opt, x, &value) > 0);
    assert(x[0] >= 0.3 && x[1] >= 0.4 && value <= 0.28);
    assert(trace.first >= trace.second && trace.second >= trace.objective);
    assert(trace.objective > 0);
    nlopt_destroy(opt);
}

static double stogo_rosenbrock(unsigned n, const double *x, double *gradient,
                               void *data)
{
    int *calls = data;
    assert(n == 2 && gradient != NULL);
    assert(x[0] >= -2.0 && x[0] <= 2.0 && x[1] >= -2.0 && x[1] <= 2.0);
    ++*calls;
    const double a = 1.0 - x[0];
    const double b = x[1] - x[0] * x[0];
    gradient[0] = -2.0 * a - 400.0 * x[0] * b;
    gradient[1] = 200.0 * b;
    return a * a + 100.0 * b * b;
}

static void check_stogo_rosenbrock(nlopt_algorithm algorithm)
{
    const double lower[] = { -2.0, -2.0 };
    const double upper[] = { 2.0, 2.0 };
    double x[] = { 0.0, 0.0 };
    double value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    nlopt_srand(42);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, stogo_rosenbrock, &calls) > 0);
    assert(nlopt_set_stopval(opt, 1e-6) > 0);
    assert(nlopt_set_maxeval(opt, 2000) > 0);
    assert(nlopt_optimize(opt, x, &value) > 0);
    assert(value <= 1e-6 && calls > 0);
    nlopt_destroy(opt);
}

static double praxis_rotated_quadratic(unsigned n, const double *x,
                                        double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    ++*calls;
    const double a = x[0] + x[1] - 1.0;
    const double b = x[0] - x[1] - 2.0;
    return a * a + 10.0 * b * b;
}

static double trace_praxis_initial(unsigned n, const double *x,
                                   double *gradient, void *data)
{
    struct direct_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    if (trace->calls < 5) {
        trace->points[trace->calls][0] = x[0];
        trace->points[trace->calls][1] = x[1];
    }
    ++trace->calls;
    return x[0] * x[0] + x[1] * x[1];
}

static void check_praxis_initial_transform(int scenario)
{
    double lower[] = { -2.0, -2.0 }, upper[] = { 2.0, 2.0 };
    double x[] = { 1.0, -0.5 }, value;
    if (scenario == 1) {
        x[0] = -2.0;
        x[1] = 2.0;
    } else if (scenario == 2) {
        lower[0] = 0.0; upper[0] = HUGE_VAL;
        lower[1] = -HUGE_VAL; upper[1] = 2.0;
        x[0] = 1.0; x[1] = 1.0;
    } else if (scenario == 3) {
        lower[0] = lower[1] = -HUGE_VAL;
        upper[0] = upper[1] = HUGE_VAL;
    }
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_LN_PRAXIS, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_praxis_initial, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    int status = nlopt_optimize(opt, x, &value);
    double expected_x = scenario == 1 ? -1.999999999998 : 1.0;
    double expected_y = scenario == 1 ? 1.999999999998 :
                        scenario == 2 ? 1.0 : -0.5;
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 2);
    assert(fabs(trace.points[0][0] - expected_x) < 1e-15);
    assert(fabs(trace.points[0][1] - expected_y) < 1e-15);
    nlopt_destroy(opt);
}

static void check_praxis_first_line(void)
{
    double x[] = { 1.0, 1.0 }, value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_LN_PRAXIS, 2);
    assert(opt != NULL);
    assert(nlopt_set_min_objective(opt, trace_praxis_initial, &trace) > 0);
    assert(nlopt_set_initial_step1(opt, 1.0) > 0);
    assert(nlopt_set_maxeval(opt, 5) > 0);
    int status = nlopt_optimize(opt, x, &value);
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 5);
    assert(fabs(trace.points[1][0] - 1.0001726334915007) < 1e-15);
    assert(fabs(trace.points[2][0] - 0.99982736650849935) < 1e-15);
    assert(trace.points[3][0] == 0.0 && trace.points[3][1] == 1.0);
    assert(trace.points[4][0] == 0.0 && fabs(trace.points[4][1] - 1.0001220703125) < 1e-15);
    nlopt_destroy(opt);
}

static double trace_praxis_retry(unsigned n, const double *x,
                                 double *gradient, void *data)
{
    struct direct_trace *trace = data;
    assert(n == 2 && gradient == NULL);
    if (trace->calls < 5) {
        trace->points[trace->calls][0] = x[0];
        trace->points[trace->calls][1] = x[1];
    }
    ++trace->calls;
    return x[0] == 1.0 ? 0.0 : x[0] > 1.0 ? 0.1 : 2.0;
}

static void check_praxis_retry(void)
{
    double x[] = { 1.0, 1.0 }, value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_LN_PRAXIS, 2);
    assert(opt != NULL);
    assert(nlopt_set_min_objective(opt, trace_praxis_retry, &trace) > 0);
    assert(nlopt_set_initial_step1(opt, 1.0) > 0);
    assert(nlopt_set_maxeval(opt, 5) > 0);
    int status = nlopt_optimize(opt, x, &value);
    const double expected[] = {
        1.0, 1.0001451817853169, 0.99985481821468325,
        1.00006567747431, 0.99985481821468325
    };
    assert(status == NLOPT_MAXEVAL_REACHED && trace.calls == 5);
    for (int i = 0; i < 5; ++i) {
        assert(fabs(trace.points[i][0] - expected[i]) < 1e-15);
        assert(trace.points[i][1] == 1.0);
    }
    nlopt_destroy(opt);
}

static void check_praxis_rotated_quadratic(int bounded)
{
    const double lower[] = { -2.0, -2.0 };
    const double upper[] = { 2.0, 2.0 };
    double x[] = { 0.0, 0.0 };
    double value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(NLOPT_LN_PRAXIS, 2);
    assert(opt != NULL);
    nlopt_srand(42);
    if (bounded) {
        assert(nlopt_set_lower_bounds(opt, lower) > 0);
        assert(nlopt_set_upper_bounds(opt, upper) > 0);
    }
    assert(nlopt_set_min_objective(opt, praxis_rotated_quadratic, &calls) > 0);
    assert(nlopt_set_stopval(opt, 1e-6) > 0);
    assert(nlopt_set_maxeval(opt, 5000) > 0);
    assert(nlopt_optimize(opt, x, &value) > 0);
    assert(value <= 1e-6 && calls > 0);
    nlopt_destroy(opt);
}

static double praxis_rosenbrock(unsigned n, const double *x, double *gradient,
                                void *data)
{
    int *calls = data;
    assert(n == 2 && gradient == NULL);
    ++*calls;
    const double a = 1.0 - x[0];
    const double b = x[1] - x[0] * x[0];
    return a * a + 100.0 * b * b;
}

static void check_praxis_rosenbrock(void)
{
    double x[] = { -1.2, 1.0 };
    double value;
    int calls = 0;
    nlopt_opt opt = nlopt_create(NLOPT_LN_PRAXIS, 2);
    assert(opt != NULL);
    nlopt_srand(42);
    assert(nlopt_set_min_objective(opt, praxis_rosenbrock, &calls) > 0);
    assert(nlopt_set_stopval(opt, 1e-4) > 0);
    assert(nlopt_set_maxeval(opt, 10000) > 0);
    assert(nlopt_optimize(opt, x, &value) > 0);
    assert(value <= 1e-4 && calls > 0);
    nlopt_destroy(opt);
}

static void check_esch_initialization(void)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.25, 0.5 };
    double value;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_GN_ESCH, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 1);
    assert(trace.points[0][0] == 0.25 && trace.points[0][1] == 0.5);
    nlopt_destroy(opt);
}

static double trace_gradient_objective(unsigned n, const double *x,
                                       double *gradient, void *data)
{
    struct direct_trace *trace = data;
    assert(n == 2 && gradient != NULL);
    if (trace->calls < 5) {
        trace->points[trace->calls][0] = x[0];
        trace->points[trace->calls][1] = x[1];
    }
    ++trace->calls;
    gradient[0] = 2.0 * x[0];
    gradient[1] = 2.0 * x[1];
    return x[0] * x[0] + x[1] * x[1];
}

static double trace_gradient_inequality(unsigned n, const double *x,
                                        double *gradient, void *data)
{
    int *calls = data;
    assert(n == 2 && gradient != NULL);
    ++*calls;
    gradient[0] = -1.0;
    gradient[1] = 0.0;
    return 0.5 - x[0];
}

static void check_ccsa_initialization(nlopt_algorithm algorithm)
{
    const double lower[] = { -1.0, -1.0 };
    const double upper[] = { 1.0, 1.0 };
    double x[] = { 0.25, 0.5 };
    double value;
    int inequality_calls = 0;
    struct direct_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(algorithm, 2);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_gradient_objective, &trace) > 0);
    assert(nlopt_add_inequality_constraint(opt, trace_gradient_inequality,
                                           &inequality_calls, 1e-6) > 0);
    assert(nlopt_set_maxeval(opt, 1) > 0);
    assert(nlopt_optimize(opt, x, &value) == NLOPT_MAXEVAL_REACHED);
    assert(trace.calls == 1 && inequality_calls == 1);
    assert(trace.points[0][0] == 0.25 && trace.points[0][1] == 0.5);
    nlopt_destroy(opt);
}

struct direct_3d_trace {
    int calls;
    double points[11][3];
};

static double trace_direct_3d(unsigned n, const double *x, double *gradient, void *data)
{
    struct direct_3d_trace *trace = data;
    assert(n == 3 && gradient == NULL);
    if (trace->calls < 11)
        memcpy(trace->points[trace->calls], x, 3 * sizeof(double));
    ++trace->calls;
    return x[0];
}

static void check_direct_l_noncube(void)
{
    const double lower[] = { 0.0, 0.0, 0.0 };
    const double upper[] = { 1.0, 1.0, 1.0 };
    double x[] = { 0.5, 0.5, 0.5 };
    double value;
    struct direct_3d_trace trace = { 0 };
    nlopt_opt opt = nlopt_create(NLOPT_GN_DIRECT_L, 3);
    assert(opt != NULL);
    assert(nlopt_set_lower_bounds(opt, lower) > 0);
    assert(nlopt_set_upper_bounds(opt, upper) > 0);
    assert(nlopt_set_min_objective(opt, trace_direct_3d, &trace) > 0);
    assert(nlopt_set_maxeval(opt, 11) > 0);
    assert(nlopt_optimize(opt, x, &value) > 0);
    assert(trace.calls >= 11);
    int varied_y = 0, varied_z = 0;
    for (int i = 7; i < 11; ++i) {
        assert(fabs(trace.points[i][0] - 1.0 / 6.0) < 1e-12);
        assert((trace.points[i][1] == 0.5) != (trace.points[i][2] == 0.5));
        varied_y |= trace.points[i][1] != 0.5;
        varied_z |= trace.points[i][2] != 0.5;
    }
    assert(varied_y && varied_z);
    nlopt_destroy(opt);
}

int main(void)
{
    check_sobol_reference(1, 0);
    check_sobol_reference(2, 0);
    check_sobol_reference(13, 1);
    check_sobol_reference(1111, 0);
    check_sobol_reference(1111, 1);
    check_nlopt_mt_reference(5489UL);
    check_nlopt_mt_reference(42UL);
    check_nlopt_direct_trace(0);
    check_nlopt_direct_trace(1);
    check_nlopt_direct_initial_stop(NLOPT_GN_DIRECT, 0);
    check_nlopt_direct_initial_stop(NLOPT_GN_DIRECT, 1);
    check_nlopt_direct_initial_stop(NLOPT_GN_DIRECT_L, 0);
    check_nlopt_direct_initial_stop(NLOPT_GN_DIRECT_L, 1);
    check_nlopt_direct_3d();
    check_nlopt_direct_epsilon();
    check_nlopt_direct_l_trace(0);
    check_nlopt_direct_l_trace(1);
    check_nlopt_direct_noscal_trace(NLOPT_GN_DIRECT_NOSCAL);
    check_nlopt_direct_noscal_trace(NLOPT_GN_DIRECT_L_NOSCAL);
    check_nlopt_direct_noscal_trace(NLOPT_GN_DIRECT_L_RAND_NOSCAL);
    check_nlopt_random_direct(42UL);
    check_nlopt_random_direct(19UL);
    for (int scenario = 0; scenario < 5; ++scenario) {
        check_nlopt_direct_tolerance(NLOPT_GN_DIRECT, scenario);
        check_nlopt_direct_tolerance(NLOPT_GN_DIRECT_L, scenario);
        check_nlopt_direct_tolerance(NLOPT_GN_DIRECT_L_RAND, scenario);
        check_nlopt_direct_tolerance(NLOPT_GN_DIRECT_NOSCAL, scenario);
    }
    check_direct_fixed_axis_tolerance(NLOPT_GN_DIRECT);
    check_direct_fixed_axis_tolerance(NLOPT_GN_DIRECT_NOSCAL);
    check_direct_equal_target();
    check_direct_tolerance_priority();
    check_crs2_trace(42UL);
    check_crs2_trace(19UL);
    check_crs2_plateau();
    check_crs2_fixed();
    for (int i = 0; i < 8; ++i) check_crs2_tolerance(i);
    check_crs2_fixed_weights();
    check_esch_trace(42UL);
    check_esch_trace(19UL);
    check_esch_fixed();
    check_esch_initial(2.0, NLOPT_STOPVAL_REACHED);
    check_esch_initial(1.0, NLOPT_MAXEVAL_REACHED);
    check_isres_trace(42UL);
    check_isres_trace(19UL);
    check_isres_unconstrained();
    check_isres_fixed();
    for (int i = 0; i < 8; ++i) check_isres_tolerance(i);
    check_isres_constraint_tolerances(0);
    check_isres_constraint_tolerances(1);
    check_isres_fixed_weights();
    check_mlsl_trace(NLOPT_GN_MLSL, 42UL);
    check_mlsl_trace(NLOPT_GN_MLSL, 19UL);
    check_mlsl_trace(NLOPT_GD_MLSL, 42UL);
    check_mlsl_trace(NLOPT_GD_MLSL, 19UL);
    check_mlsl_flat();
    check_mlsl_fixed();
    check_mlsl_population();
    check_mlsl_1d();
    check_mlsl_subplex(42UL);
    check_mlsl_sobol(NLOPT_GN_MLSL_LDS, NLOPT_LN_NELDERMEAD);
    check_mlsl_sobol(NLOPT_GN_MLSL_LDS, NLOPT_LN_SBPLX);
    check_mlsl_sobol(NLOPT_GD_MLSL_LDS, NLOPT_LN_NELDERMEAD);
    check_mlsl_sobol(NLOPT_GD_MLSL_LDS, NLOPT_LN_SBPLX);
    check_mlsl_all_fixed(NLOPT_GN_MLSL);
    check_mlsl_all_fixed(NLOPT_GN_MLSL_LDS);
    check_mlsl_sobol_population();
    check_auglag_trace(NLOPT_AUGLAG, NLOPT_LN_NELDERMEAD, 80, 0);
    check_auglag_trace(NLOPT_AUGLAG, NLOPT_LN_SBPLX, 80, 0);
    check_auglag_trace(NLOPT_AUGLAG, NLOPT_LN_NELDERMEAD, 1, 0);
    check_auglag_trace(NLOPT_AUGLAG, NLOPT_LN_NELDERMEAD, 80, 1);
    check_auglag_trace(NLOPT_AUGLAG, NLOPT_LN_NELDERMEAD, 80, 2);
    check_auglag_trace(NLOPT_AUGLAG, NLOPT_LN_NELDERMEAD, 80, 3);
    check_auglag_trace(NLOPT_AUGLAG, NLOPT_LN_NELDERMEAD, 80, 4);
    check_auglag_trace(NLOPT_LD_AUGLAG, NLOPT_LN_NELDERMEAD, 80, 0);
    check_auglag_trace(NLOPT_LD_AUGLAG, NLOPT_LN_SBPLX, 80, 0);
    check_auglag_eq(NLOPT_AUGLAG_EQ, NLOPT_LN_NELDERMEAD, 0);
    check_auglag_eq(NLOPT_LN_AUGLAG_EQ, NLOPT_LN_SBPLX, 0);
    check_auglag_eq(NLOPT_AUGLAG_EQ, NLOPT_LN_NELDERMEAD, 1);
    check_auglag_eq(NLOPT_LN_AUGLAG_EQ, NLOPT_LN_SBPLX, 1);
    check_auglag_eq(NLOPT_LD_AUGLAG_EQ, NLOPT_LN_NELDERMEAD, 0);
    check_auglag_eq(NLOPT_LD_AUGLAG_EQ, NLOPT_LN_SBPLX, 1);
    check_unscaled_direct(NLOPT_GN_DIRECT_NOSCAL);
    check_unscaled_direct(NLOPT_GN_DIRECT_L_NOSCAL);
    check_direct_l_noncube();
    check_random_direct_l();
    check_pinned_noscal_variants();
    check_crs_initialization();
    check_mlsl_initialization(NLOPT_GN_MLSL, NLOPT_LN_NELDERMEAD);
    check_mlsl_initialization(NLOPT_GN_MLSL_LDS, NLOPT_LN_NELDERMEAD);
    check_mlsl_initialization(NLOPT_GD_MLSL, NLOPT_LD_SLSQP);
    check_mlsl_initialization(NLOPT_GD_MLSL_LDS, NLOPT_LD_SLSQP);
    check_local_initialization(NLOPT_LN_SBPLX);
    check_local_initialization(NLOPT_LN_BOBYQA);
    check_local_initialization(NLOPT_LN_NEWUOA_BOUND);
    check_unbounded_newuoa_initialization();
    check_constrained_initialization(NLOPT_GN_ISRES);
    check_constrained_initialization(NLOPT_LN_COBYLA);
    check_original_direct_inequality(NLOPT_GN_ORIG_DIRECT);
    check_original_direct_inequality(NLOPT_GN_ORIG_DIRECT_L);
    check_original_direct_infeasible_selection(NLOPT_GN_ORIG_DIRECT);
    check_original_direct_infeasible_selection(NLOPT_GN_ORIG_DIRECT_L);
    check_nlopt_simplex_trace(0);
    check_nlopt_simplex_trace(1);
    check_nlopt_simplex_trace(2);
    for (int scenario = 0; scenario < 6; ++scenario) {
        check_nlopt_simplex_tolerance(NLOPT_LN_NELDERMEAD, scenario);
        check_nlopt_simplex_tolerance(NLOPT_LN_SBPLX, scenario);
    }
    check_nlopt_simplex_fixed_weights(NLOPT_LN_NELDERMEAD);
    check_nlopt_simplex_fixed_weights(NLOPT_LN_SBPLX);
    check_nlopt_subplex_trace(0);
    check_nlopt_subplex_trace(1);
    check_ags_indexed_constraints();
    check_stogo_rosenbrock(NLOPT_GD_STOGO);
    check_stogo_rosenbrock(NLOPT_GD_STOGO_RAND);
    check_praxis_rotated_quadratic(0);
    check_praxis_rotated_quadratic(1);
    check_praxis_rosenbrock();
    check_praxis_initial_transform(0);
    check_praxis_initial_transform(1);
    check_praxis_initial_transform(2);
    check_praxis_initial_transform(3);
    check_praxis_first_line();
    check_praxis_retry();
    check_esch_initialization();
    check_ccsa_initialization(NLOPT_LD_CCSAQ);
    check_ccsa_initialization(NLOPT_LD_MMA);
    const double point[2] = { 1.0, 1.0 };
    const double outside[2] = { 3.0, 0.0 };
    struct probe_measurements measurements = { 0 };
    measurements.bounded = 1;
    double gradient[2];
    assert(sphere(2, outside, gradient, &measurements) == 9.0);
    assert(gradient[0] == 6.0 && gradient[1] == 0.0);
    assert(measurements.objective_calls == 1 && measurements.objective_gradients == 1);
    assert(measurements.outside_bounds == 1);
    measurements.shifted = 1;
    assert(sphere(2, point, gradient, &measurements) == 10.0);
    assert(gradient[0] == -6.0 && gradient[1] == 2.0);
    measurements.shifted = 0;
    assert(inequality(2, point, gradient, &measurements) == 0.5);
    assert(gradient[0] == 1.0 && gradient[1] == 0.0);
    assert(equality(2, point, gradient, &measurements) == 0.75);
    assert(gradient[0] == 0.0 && gradient[1] == 1.0);
    assert(measurements.inequality_calls == 1 && measurements.inequality_gradients == 1);
    assert(measurements.equality_calls == 1 && measurements.equality_gradients == 1);
    measurements.active_constraints = 1;
    assert(inequality(2, point, gradient, &measurements) == 0.0);
    assert(gradient[0] == -1.0 && gradient[1] == 0.0);
    const double infeasible[2] = { 0.0, 0.25 };
    assert(inequality(2, infeasible, gradient, &measurements) == 1.0);
    measurements.active_constraints = 0;
    struct probe_measurements score = { .active_constraints = 1 };
    const double outside_tolerance[2] = { 1.0, 0.25000002 };
    const double feasible_point[2] = { 1.0, 0.25 };
    sphere(2, outside_tolerance, NULL, &score);
    assert(!score.has_feasible_best && !score.feasible_hit);
    sphere(2, feasible_point, NULL, &score);
    assert(score.has_feasible_best && score.feasible_hit == 2);
    assert(score.feasible_best == 1.0625 && score.budget_feasible_best == 1.0625);
    struct probe_measurements overshoot = { .active_constraints = 1 };
    const double feasible_miss[2] = { 1.01, 0.25 };
    sphere(2, feasible_miss, NULL, &overshoot);
    assert(overshoot.has_budget_feasible_best && !overshoot.feasible_hit);
    double before_budget = overshoot.budget_feasible_best;
    overshoot.objective_calls = probe_maxeval;
    sphere(2, feasible_point, NULL, &overshoot);
    assert(overshoot.feasible_hit == probe_maxeval + 1);
    assert(overshoot.feasible_best == 1.0625);
    assert(overshoot.budget_feasible_best == before_budget);
    FILE *out = tmpfile();
    assert(out != NULL);

    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    assert(probe(out, NLOPT_LN_NELDERMEAD, major, minor, patch));
    rewind(out);

    char row[1024];
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"algorithm\":\"NLOPT_LN_NELDERMEAD\"") != NULL);
    assert(strstr(row, "\"phase\":\"optimize\"") != NULL);
    const char *result = strstr(row, "\"result\":");
    const char *evaluations = strstr(row, "\"evaluations\":");
    const char *value = strstr(row, "\"value\":");
    assert(result != NULL && strtol(result + strlen("\"result\":"), NULL, 10) > 0);
    assert(evaluations != NULL &&
           strtol(evaluations + strlen("\"evaluations\":"), NULL, 10) > 0);
    assert(value != NULL && strtod(value + strlen("\"value\":"), NULL) <= 1.0e-6);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe(out, NLOPT_LD_LBFGS_NOCEDAL, major, minor, patch));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"algorithm\":\"NLOPT_LD_LBFGS_NOCEDAL\"") != NULL);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe_case(out, NLOPT_LN_NELDERMEAD, major, minor, patch, BOX_INEQUALITY));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"case\":\"box_inequality\"") != NULL);
    assert(strstr(row, "\"phase\":\"setup\",\"step\":\"inequality\"") != NULL);
    assert(strstr(row, "\"result\":-2") != NULL);
    assert(strstr(row, "\"final\":null,\"constraint_value\":null") != NULL);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe_case(out, NLOPT_LN_COBYLA, major, minor, patch, BOX_EQUALITY));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"case\":\"box_equality\"") != NULL);
    assert(strstr(row, "\"phase\":\"optimize\",\"step\":\"optimize\"") != NULL);
    assert(strstr(row, "\"constraint_value\":null") == NULL);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe_case(out, NLOPT_LN_COBYLA, major, minor, patch, BOX_BOTH));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"case\":\"box_both\"") != NULL);
    assert(strstr(row, "\"phase\":\"optimize\"") != NULL);
    assert(strstr(row, "\"inequality_value\":null") == NULL);
    assert(strstr(row, "\"equality_value\":null") == NULL);
    const char *inequality_calls = strstr(row, "\"inequality_calls\":");
    const char *equality_calls = strstr(row, "\"equality_calls\":");
    assert(inequality_calls != NULL &&
           strtol(inequality_calls + strlen("\"inequality_calls\":"), NULL, 10) > 0);
    assert(equality_calls != NULL &&
           strtol(equality_calls + strlen("\"equality_calls\":"), NULL, 10) > 0);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe_case(out, NLOPT_LD_LBFGS, major, minor, patch, PARTIAL_BOUNDS));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"case\":\"partial_bounds\"") != NULL);
    assert(strstr(row, "\"lower\":[-2,null],\"upper\":[2,null]") != NULL);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe_case(out, NLOPT_LD_SLSQP, major, minor, patch, ACTIVE_CONSTRAINTS));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"case\":\"active_constraints\"") != NULL);
    assert(strstr(row, "\"phase\":\"optimize\"") != NULL);
    assert(strstr(row, "\"feasible_score\":{") != NULL);
    const char *ineq = strstr(row, "\"inequality_value\":");
    const char *eq = strstr(row, "\"equality_value\":");
    const char *objective = strstr(row, "\"value\":");
    assert(ineq != NULL && strtod(ineq + strlen("\"inequality_value\":"), NULL) <= 1e-6);
    assert(eq != NULL && fabs(strtod(eq + strlen("\"equality_value\":"), NULL)) <= 1e-6);
    assert(objective != NULL && fabs(strtod(objective + strlen("\"value\":"), NULL) - 1.0625) <= 1e-5);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe_case_local(out, NLOPT_AUGLAG, major, minor, patch, ACTIVE_CONSTRAINTS, 1));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"algorithm\":\"NLOPT_AUGLAG\"") != NULL);
    assert(strstr(row, "\"local_optimizer\":\"NLOPT_LN_NELDERMEAD\"") != NULL);
    assert(strstr(row, "\"local_xtol_rel\":0.05,\"local_maxeval\":100") != NULL);
    assert(strstr(row, "\"evaluations\":101") != NULL);
    assert(fclose(out) == 0);

    out = tmpfile();
    assert(out != NULL);
    assert(probe_case(out, NLOPT_LN_NEWUOA, major, minor, patch, ACTIVE_BOX));
    rewind(out);
    assert(fgets(row, sizeof(row), out) != NULL);
    assert(strstr(row, "\"case\":\"active_box\"") != NULL);
    const char *outside_count = strstr(row, "\"outside_bounds\":");
    assert(outside_count != NULL &&
           strtol(outside_count + strlen("\"outside_bounds\":"), NULL, 10) > 0);
    assert(fclose(out) == 0);
    return 0;
}
