#include <assert.h>
#include <math.h>
#include "bobyqa.c"

static int samples;
static int nonlinear;
static int verify_trace;
static const double quadratic_trace[][2] = {
    {0, 0}, {0.5, 0}, {0, 0.5}, {-0.5, 0}, {0, -0.5}, {-0.5, 0.5},
    {-0.57142857142857129, 0.54285714285714282},
    {-0.54269826531506982, 0.58377864711376193},
    {-0.59545530402681834, 0.58670592984894376},
    {-0.61751164021527594, 0.52345738071427494},
    {-0.571495255910209, 0.53785758755892787},
    {-0.56644327189462107, 0.54247401290948039},
};
static const double nonlinear_trace[][2] = {
    {0, 0}, {0.5, 0}, {0, 0.5}, {-0.5, 0}, {0, -0.5}, {-0.5, 0.5},
    {-0.51973684210526283, 0.51743421052631555},
    {-0.46770907998304317, 0.53817455283901172},
    {-0.46736125963708014, 0.47841940607698169},
    {-0.44581019572369274, 0.43330231791516555},
    {-0.47838361451271832, 0.48275864077323871},
    {-0.48211103456876875, 0.47942602322456124},
    {-0.47583268102687004, 0.48373145757204178},
    {-0.47083560079404851, 0.48390230588705896},
    {-0.47479014956804755, 0.47884135244460679},
};

static double objective(unsigned n, const double *x, double *gradient, void *data)
{
    (void)data;
    assert(n == 2 && gradient == NULL);
    if (verify_trace) {
        int count = nonlinear ? 15 : 12;
        const double (*expected)[2] = nonlinear ? nonlinear_trace : quadratic_trace;
        if (samples < count) {
            assert(fabs(x[0] - expected[samples][0]) < 1e-10);
            assert(fabs(x[1] - expected[samples][1]) < 1e-10);
        }
    }
    ++samples;
    return (x[0] + 0.3) * (x[0] + 0.3) +
           2 * (x[1] - 0.4) * (x[1] - 0.4) + x[0] * x[1] +
           (nonlinear ? 0.3*x[0]*x[0]*x[0]*x[0] + 0.2*x[1]*x[1]*x[1] : 0);
}

static void check(int use_nonlinear, int maxeval)
{
    double x[] = {0, 0}, lo[] = {-2, -2}, hi[] = {2, 2}, dx[] = {0.5, 0.5};
    double value;
    int evaluations = 0, force = 0;
    nlopt_stopping stop = {0};
    stop.n = 2; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = maxeval; stop.force_stop = &force; stop.xtol_rel = 1e-5;
    nonlinear = use_nonlinear; samples = 0; verify_trace = 1;
    nlopt_result result = bobyqa(2, 6, x, lo, hi, dx, &stop, &value,
                                 objective, NULL);
    assert(samples == evaluations);
    if (maxeval == 100) {
        assert(result == NLOPT_XTOL_REACHED);
        assert(evaluations == (nonlinear ? 27 : 23));
        if (nonlinear) {
            assert(fabs(x[0] + 0.47694611071905491) < 1e-8);
            assert(fabs(x[1] - 0.48408568509058308) < 1e-8);
            assert(fabs(value + 0.14722021097466798) < 1e-12);
            return;
        }
    } else {
        assert(result == NLOPT_MAXEVAL_REACHED && evaluations == maxeval);
        if (nonlinear) {
            assert(fabs(x[0] + 0.47583268102687004) < 1e-10);
            assert(fabs(x[1] - 0.48373145757204178) < 1e-10);
            assert(fabs(value + 0.14721857143789902) < 1e-10);
            return;
        }
    }
    assert(fabs(x[0] + 0.57142857142857129) < 1e-10);
    assert(fabs(x[1] - 0.54285714285714282) < 1e-10);
    assert(fabs(value + 0.19571428571428573) < 1e-10);
}

static void check_stops(double target, double ftol, int maxeval, int boundary,
                        int expected_result, int expected_evaluations,
                        double expected_x0, double expected_x1, double expected_value)
{
    double x[] = {0, boundary ? 2 : 0}, lo[] = {boundary ? 0 : -2, -2};
    double hi[] = {2, 2}, dx[] = {0.5, 0.5}, value;
    int evaluations = 0, force = 0;
    nlopt_stopping stop = {0};
    stop.n = 2; stop.minf_max = target; stop.nevals_p = &evaluations;
    stop.maxeval = maxeval; stop.force_stop = &force; stop.xtol_rel = 1e-5;
    stop.ftol_abs = ftol;
    nonlinear = 0; samples = 0; verify_trace = 0;
    nlopt_result result = bobyqa(2, boundary ? 5 : 6, x, lo, hi, dx, &stop,
                                 &value, objective, NULL);
    assert(result == expected_result && evaluations == expected_evaluations);
    assert(samples == evaluations && fabs(x[0] - expected_x0) < 1e-10);
    assert(fabs(x[1] - expected_x1) < 1e-10);
    assert(fabs(value - expected_value) < 1e-10);
}

int main(void)
{
    check(0, 12);
    check(1, 15);
    check(0, 100);
    check(1, 100);
    check_stops(-HUGE_VAL, 0, 3, 0, NLOPT_MAXEVAL_REACHED, 3, 0, 0.5, 0.11);
    check_stops(-0.18, 0, 100, 0, NLOPT_MINF_MAX_REACHED, 6, -0.5, 0.5, -0.19);
    check_stops(-0.195, 0, 100, 0, NLOPT_MINF_MAX_REACHED, 7,
                -0.57142857142857129, 0.54285714285714282, -0.19571428571428573);
    check_stops(-HUGE_VAL, 0.1, 100, 0, NLOPT_FTOL_REACHED, 7,
                -0.57142857142857129, 0.54285714285714282, -0.19571428571428573);
    check_stops(-HUGE_VAL, 0, 100, 1, NLOPT_XTOL_REACHED, 19, 0, 0.4, 0.09);
    return 0;
}
