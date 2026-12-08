#include <nlopt.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int probe_maxeval = 100;

struct probe_measurements {
    int bounded;
    int partial;
    int shifted;
    int active_constraints;
    int objective_calls;
    int objective_gradients;
    int inequality_calls;
    int inequality_gradients;
    int equality_calls;
    int equality_gradients;
    int outside_bounds;
    int feasible_hit;
    int has_feasible_best;
    double feasible_best;
    double feasible_best_x[2];
    int has_budget_feasible_best;
    double budget_feasible_best;
    double budget_feasible_best_x[2];
};

static double sphere(unsigned n, const double *x, double *gradient, void *data)
{
    double value = 0.0;
    struct probe_measurements *m = data;
    if (m != NULL) {
        ++m->objective_calls;
        if (gradient != NULL)
            ++m->objective_gradients;
        if (m->bounded &&
            (x[0] < -2.0 || x[0] > 2.0 ||
             (!m->partial && (x[1] < -2.0 || x[1] > 2.0))))
            ++m->outside_bounds;
    }
    for (unsigned i = 0; i < n; ++i) {
        double coordinate = x[i] - (m != NULL && m->shifted && i == 0 ? 4.0 : 0.0);
        value += coordinate * coordinate;
        if (gradient != NULL)
            gradient[i] = 2.0 * coordinate;
    }
    if (m != NULL && m->active_constraints && n == 2 &&
        isfinite(value) && isfinite(x[0]) && isfinite(x[1]) &&
        x[0] >= -2.0 - 1e-8 && x[0] <= 2.0 + 1e-8 &&
        x[1] >= -2.0 - 1e-8 && x[1] <= 2.0 + 1e-8 &&
        1.0 - x[0] <= 1e-8 && fabs(x[1] - 0.25) <= 1e-8) {
        if (!m->has_feasible_best || value < m->feasible_best) {
            m->has_feasible_best = 1;
            m->feasible_best = value;
            m->feasible_best_x[0] = x[0];
            m->feasible_best_x[1] = x[1];
        }
        if (m->objective_calls <= probe_maxeval &&
            (!m->has_budget_feasible_best || value < m->budget_feasible_best)) {
            m->has_budget_feasible_best = 1;
            m->budget_feasible_best = value;
            m->budget_feasible_best_x[0] = x[0];
            m->budget_feasible_best_x[1] = x[1];
        }
        if (!m->feasible_hit && value <= 1.062501)
            m->feasible_hit = m->objective_calls;
    }
    return value;
}

static double inequality(unsigned n, const double *x, double *gradient, void *data)
{
    struct probe_measurements *m = data;
    if (m != NULL) {
        ++m->inequality_calls;
        if (gradient != NULL)
            ++m->inequality_gradients;
    }
    if (gradient != NULL) {
        for (unsigned i = 0; i < n; ++i)
            gradient[i] = i == 0 ? (m != NULL && m->active_constraints ? -1.0 : 1.0) : 0.0;
    }
    return m != NULL && m->active_constraints ? 1.0 - x[0] : x[0] - 0.5;
}

static double equality(unsigned n, const double *x, double *gradient, void *data)
{
    struct probe_measurements *m = data;
    if (m != NULL) {
        ++m->equality_calls;
        if (gradient != NULL)
            ++m->equality_gradients;
    }
    if (gradient != NULL) {
        for (unsigned i = 0; i < n; ++i)
            gradient[i] = i == 1 ? 1.0 : 0.0;
    }
    return x[1] - 0.25;
}

enum probe_case {
    BOX,
    UNBOUNDED,
    BOX_INEQUALITY,
    BOX_EQUALITY,
    PARTIAL_BOUNDS,
    BOX_BOTH,
    ACTIVE_BOX,
    ACTIVE_CONSTRAINTS
};

static int uses_subsidiary(nlopt_algorithm algorithm)
{
    switch (algorithm) {
    case NLOPT_GN_MLSL:
    case NLOPT_GD_MLSL:
    case NLOPT_GN_MLSL_LDS:
    case NLOPT_GD_MLSL_LDS:
    case NLOPT_G_MLSL:
    case NLOPT_G_MLSL_LDS:
    case NLOPT_LN_AUGLAG:
    case NLOPT_LD_AUGLAG:
    case NLOPT_LN_AUGLAG_EQ:
    case NLOPT_LD_AUGLAG_EQ:
    case NLOPT_AUGLAG:
    case NLOPT_AUGLAG_EQ:
        return 1;
    default:
        return 0;
    }
}

static void json_string(FILE *out, const char *value)
{
    if (value == NULL) {
        fputs("null", out);
        return;
    }
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)value; *p; ++p) {
        if (*p == '"' || *p == '\\')
            fprintf(out, "\\%c", *p);
        else if (*p < 0x20)
            fprintf(out, "\\u%04x", (unsigned)*p);
        else
            fputc(*p, out);
    }
    fputc('"', out);
}

static int probe_case_local(FILE *out, nlopt_algorithm algorithm, int major, int minor,
                            int patch, enum probe_case scenario, int auglag_nelder_mead)
{
    const char *name = nlopt_algorithm_to_string(algorithm);
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local = NULL;
    nlopt_result result;
    double x[2] = { 1.0, 1.0 };
    const double partial_lower[2] = { -2.0, -HUGE_VAL };
    const double partial_upper[2] = { 2.0, HUGE_VAL };
    struct probe_measurements measurements = { 0 };
    measurements.bounded = scenario != UNBOUNDED;
    measurements.partial = scenario == PARTIAL_BOUNDS;
    measurements.shifted = scenario == ACTIVE_BOX;
    measurements.active_constraints = scenario == ACTIVE_CONSTRAINTS;
    double value = NAN;

    if (name == NULL || opt == NULL) {
        fprintf(stderr, "cannot create algorithm %d\n", (int)algorithm);
        nlopt_destroy(opt);
        return 0;
    }
    if (strncmp(name, "NLOPT_", 6) == 0)
        name += 6;

    const char *step = "objective";
    result = nlopt_set_min_objective(opt, sphere, &measurements);
    if (result >= 0 && scenario != UNBOUNDED) {
        step = "lower_bounds";
        result = scenario == PARTIAL_BOUNDS ?
                 nlopt_set_lower_bounds(opt, partial_lower) :
                 nlopt_set_lower_bounds1(opt, -2.0);
    }
    if (result >= 0 && scenario != UNBOUNDED) {
        step = "upper_bounds";
        result = scenario == PARTIAL_BOUNDS ?
                 nlopt_set_upper_bounds(opt, partial_upper) :
                 nlopt_set_upper_bounds1(opt, 2.0);
    }
    if (result >= 0 && (scenario == BOX_INEQUALITY || scenario == BOX_BOTH ||
                        scenario == ACTIVE_CONSTRAINTS)) {
        step = "inequality";
        result = nlopt_add_inequality_constraint(opt, inequality, &measurements, 1.0e-8);
    }
    if (result >= 0 && (scenario == BOX_EQUALITY || scenario == BOX_BOTH ||
                        scenario == ACTIVE_CONSTRAINTS)) {
        step = "equality";
        result = nlopt_add_equality_constraint(opt, equality, &measurements, 1.0e-8);
    }
    if (result >= 0) {
        step = "maxeval";
        result = nlopt_set_maxeval(opt, probe_maxeval);
    }
    if (result >= 0) {
        step = "maxtime";
        result = nlopt_set_maxtime(opt, 2.0);
    }
    if (result >= 0) {
        step = "stopval";
        result = nlopt_set_stopval(opt, 1.0e-6);
    }
    if (result >= 0 && uses_subsidiary(algorithm)) {
        step = "local_optimizer";
        local = nlopt_create(auglag_nelder_mead ? NLOPT_LN_NELDERMEAD : NLOPT_LN_COBYLA, 2);
        if (local == NULL) {
            fprintf(stderr, "cannot create subsidiary optimizer\n");
            nlopt_destroy(opt);
            return 0;
        }
        result = nlopt_set_maxeval(local, probe_maxeval);
        if (result >= 0 && auglag_nelder_mead)
            result = nlopt_set_xtol_rel(local, 0.05);
        if (result >= 0)
            result = nlopt_set_local_optimizer(opt, local);
        nlopt_destroy(local);
    }

    const char *phase = "setup";
    if (result >= 0) {
        phase = "optimize";
        step = "optimize";
        nlopt_srand(42);
        result = nlopt_optimize(opt, x, &value);
    }

    fputs("{\"algorithm\":\"NLOPT_", out);
    fputs(name, out);
    const char *case_name = scenario == BOX ? "box" :
                            scenario == UNBOUNDED ? "unbounded" :
                            scenario == BOX_INEQUALITY ? "box_inequality" :
                            scenario == BOX_EQUALITY ? "box_equality" :
                            scenario == PARTIAL_BOUNDS ? "partial_bounds" :
                            scenario == BOX_BOTH ? "box_both" :
                            scenario == ACTIVE_BOX ? "active_box" : "active_constraints";
    fprintf(out,
            "\",\"runtime_version\":\"%d.%d.%d\","
            "\"case\":\"%s\",\"dimension\":2,\"seed\":42,\"maxeval\":%d,"
            "\"maxtime_seconds\":2,\"initial\":[1,1],"
            "\"lower\":%s,\"upper\":%s,\"stopval\":1e-6,"
            "\"constraint_tolerance\":1e-8,\"local_optimizer\":",
            major, minor, patch, case_name, probe_maxeval,
            scenario == UNBOUNDED ? "null" :
            scenario == PARTIAL_BOUNDS ? "[-2,null]" : "[-2,-2]",
            scenario == UNBOUNDED ? "null" :
            scenario == PARTIAL_BOUNDS ? "[2,null]" : "[2,2]");
    json_string(out, uses_subsidiary(algorithm) ?
                (auglag_nelder_mead ? "NLOPT_LN_NELDERMEAD" : "NLOPT_LN_COBYLA") : NULL);
    if (auglag_nelder_mead)
        fputs(",\"local_xtol_rel\":0.05,\"local_maxeval\":100", out);
    fputs(",\"phase\":", out);
    json_string(out, phase);
    fputs(",\"step\":", out);
    json_string(out, step);
    fprintf(out, ",\"result\":%d,\"evaluations\":%d,\"value\":",
            (int)result, nlopt_get_numevals(opt));
    if (isfinite(value))
        fprintf(out, "%.17g", value);
    else
        fputs("null", out);
    fprintf(out,
            ",\"objective_calls\":%d,\"objective_gradients\":%d,"
            "\"inequality_calls\":%d,\"inequality_gradients\":%d,"
            "\"equality_calls\":%d,\"equality_gradients\":%d,"
            "\"outside_bounds\":%d",
            measurements.objective_calls, measurements.objective_gradients,
            measurements.inequality_calls, measurements.inequality_gradients,
            measurements.equality_calls, measurements.equality_gradients,
            measurements.outside_bounds);
    if (scenario == ACTIVE_CONSTRAINTS) {
        fputs(",\"feasible_score\":{\"feasibility_tolerance\":1e-8,"
              "\"target_value\":1.062501,\"hit_evaluation\":", out);
        if (measurements.feasible_hit)
            fprintf(out, "%d", measurements.feasible_hit);
        else
            fputs("null", out);
        fputs(",\"best_value\":", out);
        if (measurements.has_feasible_best) {
            fprintf(out, "%.17g,\"best_x\":[%.17g,%.17g]",
                    measurements.feasible_best, measurements.feasible_best_x[0],
                    measurements.feasible_best_x[1]);
        } else {
            fputs("null,\"best_x\":null", out);
        }
        fputs(",\"best_within_budget\":", out);
        if (measurements.has_budget_feasible_best) {
            fprintf(out, "%.17g,\"best_x_within_budget\":[%.17g,%.17g]",
                    measurements.budget_feasible_best,
                    measurements.budget_feasible_best_x[0],
                    measurements.budget_feasible_best_x[1]);
        } else {
            fputs("null,\"best_x_within_budget\":null", out);
        }
        fputc('}', out);
    }
    fputs(",\"final\":", out);
    if (strcmp(phase, "optimize") == 0 && isfinite(x[0]) && isfinite(x[1]))
        fprintf(out, "[%.17g,%.17g]", x[0], x[1]);
    else
        fputs("null", out);
    fputs(",\"constraint_value\":", out);
    if (strcmp(phase, "optimize") == 0 && isfinite(x[0]) && isfinite(x[1]) &&
        (scenario == BOX_INEQUALITY || scenario == BOX_EQUALITY))
        fprintf(out, "%.17g", scenario == BOX_INEQUALITY ? x[0] - 0.5 : x[1] - 0.25);
    else
        fputs("null", out);
    fputs(",\"inequality_value\":", out);
    if (strcmp(phase, "optimize") == 0 && isfinite(x[0]) && isfinite(x[1]) &&
        (scenario == BOX_INEQUALITY || scenario == BOX_BOTH ||
         scenario == ACTIVE_CONSTRAINTS))
        fprintf(out, "%.17g", scenario == ACTIVE_CONSTRAINTS ? 1.0 - x[0] : x[0] - 0.5);
    else
        fputs("null", out);
    fputs(",\"equality_value\":", out);
    if (strcmp(phase, "optimize") == 0 && isfinite(x[0]) && isfinite(x[1]) &&
        (scenario == BOX_EQUALITY || scenario == BOX_BOTH ||
         scenario == ACTIVE_CONSTRAINTS))
        fprintf(out, "%.17g", x[1] - 0.25);
    else
        fputs("null", out);
    fputs(",\"message\":", out);
    json_string(out, nlopt_get_errmsg(opt));
    fputs("}\n", out);
    nlopt_destroy(opt);
    return !ferror(out);
}

static int probe_case(FILE *out, nlopt_algorithm algorithm, int major, int minor,
                      int patch, enum probe_case scenario)
{
    return probe_case_local(out, algorithm, major, minor, patch, scenario, 0);
}

static int probe(FILE *out, nlopt_algorithm algorithm, int major, int minor,
                 int patch)
{
    return probe_case(out, algorithm, major, minor, patch, BOX);
}

int main(int argc, char **argv)
{
    if (argc != 2 && !(argc == 3 &&
        (strcmp(argv[2], "--matrix") == 0 || strcmp(argv[2], "--auglag") == 0))) {
        fprintf(stderr, "usage: %s NEW_OUTPUT.jsonl [--matrix|--auglag]\n", argv[0]);
        return 2;
    }
    FILE *out = fopen(argv[1], "wx");
    if (out == NULL) {
        perror("cannot create probe output");
        return 1;
    }
    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    if (argc == 3 && strcmp(argv[2], "--auglag") == 0) {
        if (!probe_case_local(out, NLOPT_AUGLAG, major, minor, patch,
                              ACTIVE_CONSTRAINTS, 1)) {
            fprintf(stderr, "probe failed; output may be incomplete\n");
            fclose(out);
            return 1;
        }
        if (fclose(out) != 0) {
            perror("cannot finish probe output");
            return 1;
        }
        return 0;
    }
    for (int i = 0; i < (int)NLOPT_NUM_ALGORITHMS; ++i) {
        if (argc == 2) {
            if (!probe(out, (nlopt_algorithm)i, major, minor, patch)) {
                fprintf(stderr, "probe failed; output may be incomplete\n");
                fclose(out);
                return 1;
            }
        } else {
            for (int scenario = BOX; scenario <= ACTIVE_CONSTRAINTS; ++scenario) {
                if (!probe_case(out, (nlopt_algorithm)i, major, minor, patch,
                                (enum probe_case)scenario)) {
                    fprintf(stderr, "probe failed; output may be incomplete\n");
                    fclose(out);
                    return 1;
                }
            }
        }
    }
    if (fclose(out) != 0) {
        perror("cannot finish probe output");
        return 1;
    }
    return 0;
}
