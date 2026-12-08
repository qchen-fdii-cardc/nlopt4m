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
static void bobyqa_probe_model_before(int, int, int, int, double *, double *,
                                      double *, double *, double *, double *,
                                      double *, double *, double *, double *,
                                      double *, double *, double, double,
                                      double, double, double);
static void bobyqa_probe_model_after(int, int, int, double *, double *, double *,
                                     double *, double *, double *, double *, double *);
static void bobyqa_probe_least_before(int, int, int, double, double,
                                      double *, double *, double *);
static void bobyqa_probe_least_after(int, int, int, double *, double *, double *);
static void bobyqa_probe_force_gradient(int, double *, int *);
static void bobyqa_probe_shift_before(int, int, int, double *, double *, double *,
                                      double *, double *, double *, double *,
                                      double *, double *, double *);
static void bobyqa_probe_shift_after(int, int, int, double *, double *, double *,
                                     double *, double *, double *, double *,
                                     double *, double *, double *);
#include "bobyqa-instrumented.c"

static int samples;
static int selections;
static int improvements;
static int model_samples;
static int nonlinear;
static int least_samples;
static int forced;
static int shifts;

static void check_values(const char *, const double *, const double *, int);

static void bobyqa_probe_shift_before(int n, int npt, int best, double *base,
                                      double *points, double *point, double *trial,
                                      double *lower, double *upper, double *hessian,
                                      double *implicit, double *bmat, double *zmat)
{
    const double expected_point[] = {-0.57142857142857129, 0.54285714285714282};
    const double expected_points[] = {
        -0.57142857142857129, -0.5, -0.61751164021527594, -0.54269826531506982, -0.59545530402681834, -0.5,
        0.54285714285714282, 0, 0.52345738071427494, 0.58377864711376193, 0.58670592984894376, 0.5,
    };
    const double expected_bmat[] = {
        -445.18442056492341, -2.31858500258959, 109.02836455888456, -21.683023560680308, 198.13055879449578, 162.02710577481284, 0, 0,
        -31.447344926376825, -3.412721469522328, 78.600887562988206, 114.39654686591636, -124.40182896974549, -33.7355390632599, 0, 0,
    };
    (void)base; (void)trial; (void)lower; (void)upper;
    (void)hessian; (void)implicit; (void)zmat;
    if (shifts != 0) return;
    assert(n == 2 && npt == 6 && best == 1);
    check_values("shift point before", point, expected_point, 2);
    check_values("shift points before", points, expected_points, 12);
    check_values("shift bmat before", bmat, expected_bmat, 16);
}

static void bobyqa_probe_shift_after(int n, int npt, int best, double *base,
                                     double *points, double *point, double *trial,
                                     double *lower, double *upper, double *hessian,
                                     double *implicit, double *bmat, double *zmat)
{
    const double expected_base[] = {-0.57142857142857129, 0.54285714285714282};
    const double expected_points[] = {
        0, 0.071428571428571286, -0.046083068786704651, 0.028730306113501469, -0.024026732598247058, 0.071428571428571286,
        0, -0.54285714285714282, -0.019399762142867871, 0.040921504256619112, 0.043848786991800948, -0.042857142857142816,
    };
    const double expected_lower[] = {-1.4285714285714288, -2.5428571428571427};
    const double expected_upper[] = {2.5714285714285712, 1.4571428571428573};
    const double expected_hessian[] = {1.9999999999999929, 1.0000000000000002, 4.0000000000000018};
    const double expected_bmat[] = {
        5.3243097468839338, -0.0014662149761726084, -8.2689890868419269, 7.4721803191517404, -7.622986629332555, 3.0969518651149821, 0, 0,
        -14.83632819932906, -0.10992696760052523, -3.4810273202915454, 7.2979644062547866, 12.122831202358675, -0.99351312139227588, 0, 0,
    };
    (void)trial; (void)implicit; (void)zmat;
    if (shifts++ != 0) return;
    assert(n == 2 && npt == 6 && best == 1 && point[0] == 0 && point[1] == 0);
    check_values("shift base", base, expected_base, 2);
    check_values("shift points", points, expected_points, 12);
    check_values("shift lower", lower, expected_lower, 2);
    check_values("shift upper", upper, expected_upper, 2);
    check_values("shift hessian", hessian, expected_hessian, 3);
    check_values("shift bmat", bmat, expected_bmat, 16);
}

static void bobyqa_probe_force_gradient(int n, double *gradient, int *counter)
{
    if (!forced || least_samples != 0) return;
    assert(n == 2);
    gradient[0] = 10;
    gradient[1] = 10;
    *counter = 2;
}

static void bobyqa_probe_least_before(int n, int npt, int previous,
                                      double gqsq, double gisq, double *gradient,
                                      double *least_gradient, double *coefficients)
{
    static const double expected_gradient[] = {-0.066541602114397747, 0.041541602114397946};
    static const double expected_least[] = {-0.066541602114398302, 0.041541602114406828};
    static const double expected_coefficients[] = {
        425.95448114455797, 16.464451750863333, 23.179816413415072,
        -3.7065186400843628, 1.04721354351225, -462.93944421226428,
    };
    if (!nonlinear || least_samples != 0) return;
    assert(n == 2 && npt == 6 && previous == (forced ? 2 : 0));
    assert(fabs(gqsq - (forced ? 200 : 0.0061534895181817742)) < 1e-12);
    assert(fabs(gisq - 0.006153489518182587) < 1e-12);
    if (!forced) check_values("gradient least before", gradient, expected_gradient, 2);
    check_values("least gradient", least_gradient, expected_least, 2);
    check_values("least coefficients", coefficients, expected_coefficients, 6);
}

static void bobyqa_probe_least_after(int n, int npt, int count,
                                     double *gradient, double *hessian, double *implicit)
{
    static const double expected_gradient[] = {-0.066541602114397747, 0.041541602114397946};
    static const double expected_hessian[] = {2.15, 1, 4};
    static const double expected_implicit[] = {
        48.345374286407193, 2.2250841334702263, 2.5673247710833236,
        -0.25951740000643386, -0.13991993344915044, -52.738345857505159,
    };
    if (!nonlinear || least_samples++ != 0) return;
    assert(n == 2 && npt == 6 && count == 0);
    if (forced) {
        const double least_gradient[] = {-0.066541602114398302, 0.041541602114406828};
        const double zero_hessian[] = {0, 0, 0};
        const double least_coefficients[] = {
            425.95448114455797, 16.464451750863333, 23.179816413415072,
            -3.7065186400843628, 1.04721354351225, -462.93944421226428,
        };
        check_values("replaced gradient", gradient, least_gradient, 2);
        check_values("replaced hessian", hessian, zero_hessian, 3);
        check_values("replaced implicit", implicit, least_coefficients, 6);
    } else {
        check_values("gradient least after", gradient, expected_gradient, 2);
        check_values("hessian least after", hessian, expected_hessian, 3);
        check_values("implicit least after", implicit, expected_implicit, 6);
    }
}

static void check_values(const char *name, const double *array,
                         const double *expected, int count)
{
    for (int i = 0; i < count; ++i) {
        if (!isfinite(array[i]) || fabs(array[i] - expected[i]) > 1e-9) {
            fprintf(stderr, "%s[%d]: %.17g != %.17g\n", name, i, array[i], expected[i]);
            assert(0);
        }
    }
}

static void bobyqa_probe_model_before(int n, int npt, int best, int replacement,
                                      double *points, double *point, double *values,
                                      double *gradient, double *hessian, double *implicit,
                                      double *trial, double *step, double *bmat,
                                      double *zmat, double *weights, double *products,
                                      double beta, double denominator, double value,
                                      double prediction, double difference)
{
    static const double expected_trial[2][2] = {
        {-0.51973684210526283, 0.51743421052631555},
        {-0.46770907998304317, 0.53817455283901172},
    };
    static const double expected_gradient[2][2] = {
        {0.024999999999999578, -0.049999999999999378},
        {-0.066541602114397747, 0.041541602114397946},
    };
    static const double expected_implicit[2][6] = {
        {0, 0, 0, 0, 0, 0},
        {48.345374286407193, 2.2250841334702263, 2.5673247710833236,
         -0.25951740000643386, -0.13991993344915044, -52.738345857505159},
    };
    static const double expected_den[] = {0.0057365019672651011, 0.0014015529328559862};
    static const double expected_value[] = {-0.14346589910569688, -0.13986817433067694};
    static const double expected_prediction[] = {-0.0006825657894736646, 0.0053887263216313794};
    static const double expected_diff[] = {0.0034666666837767802, 0.00099309934769166962};
    (void)bmat; (void)zmat; (void)weights; (void)products; (void)beta;
    if (!nonlinear) {
        if (model_samples != 0) return;
        assert(n == 2 && npt == 6 && best == 6 && replacement == 1);
        assert(fabs(value + 0.19571428571428573) < 1e-12);
        assert(fabs(prediction + 0.0057142857142856978) < 1e-12);
        assert(fabs(gradient[0] - 0.1) < 1e-12);
        assert(fabs(gradient[1] + 0.1) < 1e-12);
        return;
    }
    if (model_samples >= 2) return;
    int i = model_samples;
    assert(n == 2 && npt == 6 && best == 6 && replacement == (i == 0 ? 1 : 4));
    check_values("trial", trial, expected_trial[i], 2);
    check_values("gradient before", gradient, expected_gradient[i], 2);
    check_values("implicit before", implicit, expected_implicit[i], 6);
    assert(point[0] == -0.5 && point[1] == 0.5);
    assert(points[best-1] == point[0] && points[npt+best-1] == point[1]);
    assert(fabs(step[0] - (trial[0] - point[0])) < 1e-14);
    assert(fabs(step[1] - (trial[1] - point[1])) < 1e-14);
    assert(fabs(values[best-1] + 0.14625) < 1e-12);
    assert(fabs(hessian[0] - 2.15) < 1e-12);
    assert(fabs(denominator - expected_den[i]) < 1e-12);
    assert(fabs(value - expected_value[i]) < 1e-12);
    assert(fabs(prediction - expected_prediction[i]) < 1e-12);
    assert(fabs(difference - expected_diff[i]) < 1e-12);
}

static void bobyqa_probe_model_after(int n, int npt, int best, double *points,
                                     double *point, double *values, double *gradient,
                                     double *hessian, double *implicit, double *bmat,
                                     double *zmat)
{
    static const double expected_gradient[2][2] = {
        {-0.066541602114397747, 0.041541602114397946},
        {-0.054385565691766259, 0.055912553901618436},
    };
    static const double expected_hessian[2][3] = {
        {2.1500000000000012, 1.0000000000000002, 4.0000000000000018},
        {2.0851206499983928, 1.0000000000000002, 4.0000000000000018},
    };
    static const double expected_implicit[2][6] = {
        {48.345374286407193, 2.2250841334702263, 2.5673247710833236,
         -0.25951740000643386, -0.13991993344915044, -52.738345857505159},
        {49.031943234671552, 2.6281757234715877, 2.4052544704784435,
         3.685879810335603, -0.18878912728705616, -57.302946711663701},
    };
    static const double expected_zmat[] = {
        118.09225620388912, 5.4351674683146216, 6.2711516686014246,
        -0.63391784101966686, -0.34177955746127986, -128.82287794232423,
    };
    static const double expected_bmat[] = {
        9.4156631580296626, -3.5664087967683908, 3.1690701065496167,
        -26.711313698383329, 0.92766659594780576, 16.765322634624635, 0, 0,
    };
    int i = model_samples++;
    if (!nonlinear) {
        if (i != 0) return;
        assert(n == 2 && npt == 6 && best == 1);
        assert(fabs(point[0] + 0.57142857142857129) < 1e-12);
        assert(fabs(point[1] - 0.54285714285714282) < 1e-12);
        assert(points[0] == point[0] && points[npt] == point[1]);
        assert(fabs(values[0] + 0.19571428571428573) < 1e-12);
        assert(fabs(gradient[0]) < 1e-12 && fabs(gradient[1]) < 1e-12);
        return;
    }
    if (i >= 2) return;
    assert(n == 2 && npt == 6 && best == 6);
    assert(point[0] == -0.5 && point[1] == 0.5);
    assert(points[5] == point[0] && points[npt+5] == point[1]);
    assert(fabs(values[best-1] + 0.14625) < 1e-12);
    check_values("gradient after", gradient, expected_gradient[i], 2);
    check_values("hessian after", hessian, expected_hessian[i], 3);
    check_values("implicit after", implicit, expected_implicit[i], 6);
    if (i == 0) check_values("zmat after", zmat, expected_zmat, 6);
    if (i == 1) check_values("bmat after", bmat, expected_bmat, 8);
}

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
           2 * (x[1] - 0.4) * (x[1] - 0.4) + x[0] * x[1] +
           (nonlinear ? 0.3*x[0]*x[0]*x[0]*x[0] + 0.2*x[1]*x[1]*x[1] : 0);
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
    assert(result > 0 && samples >= 2 && selections >= 1 && improvements >= 1 &&
           shifts >= 1);
    nonlinear = 1; model_samples = 0; evaluations = 0;
    x[0] = 0; x[1] = 0;
    result = bobyqa(2, 6, x, lo, hi, dx, &stop, &value, objective, NULL);
    assert(result > 0 && model_samples >= 2 && least_samples >= 1);
    forced = 1; least_samples = 0; model_samples = 0; evaluations = 0;
    stop.maxeval = 7; x[0] = 0; x[1] = 0;
    result = bobyqa(2, 6, x, lo, hi, dx, &stop, &value, objective, NULL);
    assert(result > 0 && least_samples >= 1);
    return 0;
}
