#include <assert.h>
#include <math.h>
#include "newuoa.c"

static const double traces[2][15][2] = {
    {{0.1,-0.2},{0.6,-0.2},{0.1,0.3},{-0.4,-0.2},{0.1,-0.7},
     {0.33,-0.4075},{0.28661707768316297,-0.38264196203938683},
     {0.35951889480106858,-0.42432989579517211},
     {0.33230179182706199,-0.46627306336394686},
     {0.39142642070509803,-0.38583431435153503},
     {0.36406379088734991,-0.42734863882490487},
     {0.36123359671823863,-0.43147053171108335},
     {0.36683374780914418,-0.42318602682624301},
     {0.36834022016657936,-0.42993942106580224},
     {0.36364834921237021,-0.4270704155068849}},
    {{0.1,-0.2},{0.6,-0.2},{0.1,0.3},{-0.3,-0.2},{0.1,-0.6},
     {0.32252746550066802,-0.45664451778676024},
     {0.36364455329056422,-0.48509421018264043},
     {0.35379081822146785,-0.41762396410602282},
     {0.3964286832456777,-0.41519356680442443},
     {0.35438579779690171,-0.45542491053318357},
     {0.36236216532313792,-0.42026466626901099},
     {0.36401420724119626,-0.42393927685232119},
     {0.36262576747648356,-0.42884461945874291},
     {0.36607681358365451,-0.42779257682526167},
     {0.3688564866990186,-0.42363633558021119}}
};

static int count;
static double trace[200][2];
static double objective(int n, const double *x, void *data)
{
    (void)data;
    assert(n == 2 && count < 200);
    trace[count][0] = x[0]; trace[count++][1] = x[1];
    return (x[0]-0.3)*(x[0]-0.3) + 2*(x[1]+0.4)*(x[1]+0.4)
           + 0.3*x[0]*x[1];
}

static void run(int bounded, int maxeval)
{
    int evaluations = 0, force = 0;
    double x[] = {0.1, -0.2}, minf;
    double lower[] = {-0.3, -0.6}, upper[] = {0.6, 0.4};
    nlopt_stopping stop = {0};
    stop.n = 2; stop.minf_max = -HUGE_VAL; stop.nevals_p = &evaluations;
    stop.maxeval = maxeval; stop.force_stop = &force; stop.xtol_rel = 2e-6;
    count = 0;
    nlopt_result result = newuoa(2, 5, x, bounded ? lower : NULL,
                                 bounded ? upper : NULL, 0.5, &stop, &minf,
                                 objective, NULL);
    if (maxeval == 15) {
        assert(result == NLOPT_MAXEVAL_REACHED && evaluations == 15);
        for (int i = 0; i < 15; ++i)
            for (int j = 0; j < 2; ++j)
                assert(fabs(trace[i][j] - traces[bounded][i][j]) < 1e-10);
    } else {
        assert(result == NLOPT_SUCCESS && evaluations == 29);
        assert(fabs(minf - (-0.041074589127686426)) < 1e-9);
        assert(fabs(x[0] - 0.36409607395275734) < 1e-5);
        assert(fabs(x[1] - (-0.42730720560217927)) < 1e-5);
    }
}

static void check_stops(void)
{
    for (int mode = 0; mode < 2; ++mode) {
        int evaluations = 0, force = 0;
        double x[] = {0.1, -0.2}, minf;
        nlopt_stopping stop = {0};
        stop.n = 2; stop.minf_max = mode == 0 ? 0 : -HUGE_VAL;
        stop.ftol_abs = mode == 1 ? 1 : 0;
        stop.nevals_p = &evaluations; stop.maxeval = 100; stop.force_stop = &force;
        count = 0;
        nlopt_result result = newuoa(2, 5, x, NULL, NULL, 0.5, &stop, &minf,
                                     objective, NULL);
        assert(result == (mode == 0 ? NLOPT_MINF_MAX_REACHED : NLOPT_FTOL_REACHED));
        assert(evaluations == 6 && count == 6);
        assert(fabs(minf - (-0.03933)) < 1e-12);
    }
}

int main(void)
{
    run(0, 15);
    run(1, 15);
    run(0, 100);
    run(1, 100);
    check_stops();
    return 0;
}
