#include <assert.h>
#include <math.h>
#include <stdio.h>

static void bobyqa_probe_lagrange(int, int, int, double *, double *, double *,
                                  double *, double *, double *, double *,
                                  double, double);
static void bobyqa_probe_replacement(int, int, int, int, double, double,
                                     double, double, double, double *, double *);
static void bobyqa_probe_improved(int, int, int, int, double, double,
                                  double, double, double, double *, double *);
#include "bobyqa-instrumented.c"

static int samples;
static int selections;
static int improvements;

static void bobyqa_probe_improved(int n, int npt, int best, int replacement,
                                  double beta, double denominator,
                                  double scaled, double largest, double radius,
                                  double *point, double *weights)
{
    if (improvements++ != 0) return;
    assert(n == 2 && npt == 6 && best == 6 && replacement == 1);
    assert(fabs(beta - 1.7347234759768071e-18) < 1e-14);
    assert(fabs(denominator - 0.059575843398583891) < 1e-12);
    assert(fabs(scaled - 29.845693775805813) < 1e-11);
    assert(fabs(largest - 29.845693775805746) < 1e-11);
    assert(fabs(radius - 0.1665986255670083) < 1e-12);
    assert(fabs(point[0] + 0.57142857142857129) < 1e-12);
    assert(fabs(point[1] - 0.54285714285714282) < 1e-12);
    assert(fabs(weights[0] + 0.24408163265306088) < 1e-12);
}

static void bobyqa_probe_replacement(int n, int npt, int best, int replacement,
                                     double beta, double denominator,
                                     double scaled, double largest, double radius,
                                     double *point, double *weights)
{
    if (selections++ != 0) return;
    assert(n == 2 && npt == 6 && best == 6 && replacement == 1);
    assert(fabs(beta - 1.7347234759768071e-18) < 1e-14);
    assert(fabs(denominator - 0.059575843398583891) < 1e-12);
    assert(fabs(scaled - 3.8128539775093691) < 1e-12);
    assert(fabs(largest - 3.8128539775093602) < 1e-12);
    assert(radius == 0.25 && point[0] == -0.5 && point[1] == 0.5);
    assert(fabs(weights[0] + 0.24408163265306088) < 1e-12);
}

static void bobyqa_probe_lagrange(int n, int npt, int best, double *points,
                                  double *point, double *bmat, double *zmat,
                                  double *step, double *weights, double *products,
                                  double beta, double dsq)
{
    static const double expected_points[2][2] = {
        {-0.5, 0.5}, {-0.57142857142857129, 0.54285714285714282}
    };
    static const double expected_steps[2][2] = {
        {-0.071428571428571286, 0.042857142857142816},
        {-0.024026732598247058, 0.043848786991800948}
    };
    static const double expected_weights[2][8] = {
        {-0.24408163265306088, -0.016326530612244899, -0.10857142857142826, 0.081632653061224331, 0.046530612244897906, 1.2408163265306118, 0, 0},
        {1.6295156386860268, -0.066234952157859697, 0.054643835530237855, -0.019342950630172238, 0.02591940606018758, -0.62450097748842037, 0, 0},
    };
    static const double expected_products[2][6] = {
        {0, 0.035714285714285643, 0.021428571428571408, -0.035714285714285643, -0.021428571428571408, 0.057142857142857051},
        {0.037533188708833112, 0.012013366299123529, 0.021924393495900474, -0.012013366299123529, -0.021924393495900474, 0.033937759795024003},
    };
    static const double expected_beta[] = {1.7347234759768071e-18, -1.0408340855860843e-17};
    static const double expected_dsq[] = {0.0069387755102040573, 0.0025};
    (void)bmat;
    (void)zmat;
    int sample = samples++;
    if (sample >= 2) return;
    assert(n == 2 && npt == 6 && best == (sample == 0 ? 6 : 1));
    for (int i = 0; i < n; ++i) {
        assert(fabs(point[i] - expected_points[sample][i]) < 1e-12);
        assert(fabs(step[i] - expected_steps[sample][i]) < 1e-12);
        assert(point[i] == points[i*npt + best - 1]);
    }
    for (int i = 0; i < npt + n; ++i)
        assert(isfinite(weights[i]) && fabs(weights[i] - expected_weights[sample][i]) < 1e-12);
    for (int i = 0; i < npt; ++i)
        assert(isfinite(products[i]) && fabs(products[i] - expected_products[sample][i]) < 1e-12);
    assert(isfinite(beta) && fabs(beta - expected_beta[sample]) < 1e-14);
    assert(isfinite(dsq) && fabs(dsq - expected_dsq[sample]) < 1e-14);
}

static double objective(unsigned n, const double *x, double *grad, void *data)
{
    (void)data;
    (void)grad;
    assert(n == 2);
    return (x[0] + 0.3) * (x[0] + 0.3) +
           2 * (x[1] - 0.4) * (x[1] - 0.4) + x[0] * x[1];
}

int main(void)
{
    double x[] = {0, 0}, lo[] = {-2, -2}, hi[] = {2, 2}, dx[] = {0.5, 0.5};
    double value;
    int evaluations = 0, force = 0;
    nlopt_stopping stop = {0};
    stop.n = 2; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = 20; stop.force_stop = &force; stop.xtol_rel = 1e-5;
    nlopt_result result = bobyqa(2, 6, x, lo, hi, dx, &stop, &value,
                                 objective, NULL);
    assert(result > 0 && samples >= 2 && selections >= 1 && improvements >= 1);
    return 0;
}
