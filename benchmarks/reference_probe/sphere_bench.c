#define _POSIX_C_SOURCE 200809L
#include <nlopt.h>

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double targets[] = { 1.0e-2, 1.0e-4, 1.0e-6 };
static const double pi = 3.14159265358979323846;

enum benchmark_problem {
    SPHERE,
    ROSENBROCK,
    RASTRIGIN,
    BOOTH
};

static double problem_limit(enum benchmark_problem problem)
{
    return problem == ROSENBROCK ? 3.0 :
           problem == RASTRIGIN ? 5.12 :
           problem == BOOTH ? 10.0 : 5.0;
}

static const char *problem_bounds(enum benchmark_problem problem)
{
    return problem == ROSENBROCK ? "[-3,3]" :
           problem == RASTRIGIN ? "[-5.12,5.12]" :
           problem == BOOTH ? "[-10,10]" : "[-5,5]";
}

typedef struct {
    nlopt_opt opt;
    struct timespec started;
    int evaluations;
    int gradients;
    enum benchmark_problem problem;
    int hit;
    double hit_seconds;
    int clock_error;
    int has_best;
    double best_value;
    double best_x[128];
    int budget;
    int reached_budget;
    double budget_seconds;
    int has_budget_best;
    double budget_best_value;
    double budget_best_x[128];
    int target_evaluations[3];
    double target_seconds[3];
} measurements;

static int elapsed(const struct timespec *start, double *seconds)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        return 0;
    *seconds = (double)(now.tv_sec - start->tv_sec) +
               (double)(now.tv_nsec - start->tv_nsec) * 1.0e-9;
    return isfinite(*seconds) && *seconds >= 0.0;
}

static double benchmark_objective(unsigned n, const double *x, double *gradient, void *data)
{
    measurements *m = data;
    double value = 0.0;
    int feasible = 1;
    double limit = problem_limit(m->problem);
    if (gradient != NULL)
        for (unsigned i = 0; i < n; ++i)
            gradient[i] = 0.0;
    for (unsigned i = 0; i < n; ++i) {
        if (x[i] < -limit || x[i] > limit)
            feasible = 0;
        if (m->problem == SPHERE) {
            value += x[i] * x[i];
            if (gradient != NULL)
                gradient[i] = 2.0 * x[i];
        } else if (m->problem == RASTRIGIN) {
            double angle = 2.0 * pi * x[i];
            value += x[i] * x[i] + 10.0 * (1.0 - cos(angle));
            if (gradient != NULL)
                gradient[i] = 2.0 * x[i] + 20.0 * pi * sin(angle);
        } else if (m->problem == ROSENBROCK && i + 1 < n) {
            double a = x[i] - 1.0;
            double b = x[i + 1] - x[i] * x[i];
            value += a * a + 100.0 * b * b;
            if (gradient != NULL) {
                gradient[i] += 2.0 * a - 400.0 * x[i] * b;
                gradient[i + 1] += 200.0 * b;
            }
        }
        if (m->problem == BOOTH) {
            double a = x[0] + 2.0 * x[1] - 7.0;
            double b = 2.0 * x[0] + x[1] - 5.0;
            value = a * a + b * b;
            if (gradient != NULL) {
                gradient[0] = 2.0 * a + 4.0 * b;
                gradient[1] = 4.0 * a + 2.0 * b;
            }
        }
    }
    ++m->evaluations;
    if (gradient != NULL)
        ++m->gradients;
    if (feasible && isfinite(value) && (!m->has_best || value < m->best_value)) {
        m->has_best = 1;
        m->best_value = value;
        for (unsigned i = 0; i < n; ++i)
            m->best_x[i] = x[i];
    }
    if (m->evaluations <= m->budget && feasible && isfinite(value) &&
        (!m->has_budget_best || value < m->budget_best_value)) {
        m->has_budget_best = 1;
        m->budget_best_value = value;
        for (unsigned i = 0; i < n; ++i)
            m->budget_best_x[i] = x[i];
    }
    int first_hit = !m->hit && feasible && value <= 1.0e-6;
    int at_budget = m->evaluations == m->budget;
    int new_target = 0;
    if (feasible)
        for (size_t i = 0; i < 3; ++i)
            if (!m->target_evaluations[i] && value <= targets[i]) {
                m->target_evaluations[i] = m->evaluations;
                new_target = 1;
            }
    if (first_hit)
        m->hit = m->evaluations;
    if (new_target || at_budget) {
        double seconds;
        if (!elapsed(&m->started, &seconds)) {
            m->clock_error = 1;
            nlopt_force_stop(m->opt);
        } else {
            if (first_hit)
                m->hit_seconds = seconds;
            if (new_target)
                for (size_t i = 0; i < 3; ++i)
                    if (m->target_evaluations[i] == m->evaluations)
                        m->target_seconds[i] = seconds;
            if (at_budget) {
                m->reached_budget = 1;
                m->budget_seconds = seconds;
            }
        }
    }
    return value;
}

static int positive_int(const char *text, int *out)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || text == end || *end || value < 1 || value > INT_MAX)
        return 0;
    *out = (int)value;
    return 1;
}

static int parse_double(const char *text, double *out)
{
    char *end;
    errno = 0;
    double value = strtod(text, &end);
    if (errno || text == end || *end || !isfinite(value))
        return 0;
    *out = value;
    return 1;
}

static int unsigned_seed(const char *text, uint64_t *out)
{
    if (*text == '\0')
        return 0;
    for (const char *p = text; *p; ++p)
        if (*p < '0' || *p > '9')
            return 0;
    char *end;
    errno = 0;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno || *end || value > UINT64_MAX)
        return 0;
    *out = (uint64_t)value;
    return 1;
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

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "usage: %s NEW_OUTPUT ALGORITHM SEED INITIALIZATION DIMENSION BUDGET_PER_DIM X... [--rosenbrock|--rastrigin|--booth]\n", argv[0]);
        return 2;
    }
    nlopt_algorithm algorithm;
    if (strcmp(argv[2], "LD_LBFGS") == 0)
        algorithm = NLOPT_LD_LBFGS;
    else if (strcmp(argv[2], "LD_VAR1") == 0)
        algorithm = NLOPT_LD_VAR1;
    else if (strcmp(argv[2], "LD_VAR2") == 0)
        algorithm = NLOPT_LD_VAR2;
    else if (strcmp(argv[2], "LN_NELDERMEAD") == 0)
        algorithm = NLOPT_LN_NELDERMEAD;
    else if (strcmp(argv[2], "GN_DIRECT") == 0)
        algorithm = NLOPT_GN_DIRECT;
    else {
        fprintf(stderr, "algorithm must be LD_LBFGS, LD_VAR1, LD_VAR2, LN_NELDERMEAD, or GN_DIRECT\n");
        return 2;
    }
    int n, budget_per_dimension;
    enum benchmark_problem problem =
        strcmp(argv[argc - 1], "--rosenbrock") == 0 ? ROSENBROCK :
        strcmp(argv[argc - 1], "--rastrigin") == 0 ? RASTRIGIN :
        strcmp(argv[argc - 1], "--booth") == 0 ? BOOTH : SPHERE;
    uint64_t seed;
    if (!unsigned_seed(argv[3], &seed) ||
        (algorithm == NLOPT_GN_DIRECT ? strcmp(argv[4], "box-center") != 0 :
         (strcmp(argv[4], "reference-chacha8") != 0 &&
          strcmp(argv[4], "benchmark-splitmix64") != 0)) ||
        !positive_int(argv[5], &n) || n > 128 || (problem == ROSENBROCK && n < 2) ||
        (problem == BOOTH && n != 2) ||
        !positive_int(argv[6], &budget_per_dimension) ||
        budget_per_dimension > INT_MAX / n || argc != n + 7 + (problem != SPHERE)) {
        fprintf(stderr, "invalid seed, initialization, dimension, budget, or coordinate count\n");
        return 2;
    }
    double *x = malloc((size_t)n * sizeof(*x));
    double *initial = malloc((size_t)n * sizeof(*initial));
    if (x == NULL || initial == NULL) {
        fprintf(stderr, "cannot allocate initial point\n");
        free(x);
        free(initial);
        return 1;
    }
    double limit = problem_limit(problem);
    for (int i = 0; i < n; ++i) {
        if (!parse_double(argv[i + 7], &x[i]) || x[i] < -limit || x[i] > limit ||
            (algorithm == NLOPT_GN_DIRECT && x[i] != 0.0)) {
            fprintf(stderr, "initial coordinates must be finite and within the scoring box\n");
            free(x);
            free(initial);
            return 2;
        }
        initial[i] = x[i];
    }
    FILE *out = fopen(argv[1], "wx");
    if (out == NULL) {
        perror("cannot create benchmark output");
        free(x);
        free(initial);
        return 1;
    }
    measurements m = { 0 };
    m.budget = n * budget_per_dimension;
    m.problem = problem;
    if (clock_gettime(CLOCK_MONOTONIC, &m.started) != 0) {
        perror("cannot start monotonic clock");
        fclose(out);
        free(x);
        free(initial);
        return 1;
    }
    m.opt = nlopt_create(algorithm, (unsigned)n);
    if (m.opt == NULL) {
        fprintf(stderr, "cannot create NLopt optimizer\n");
        fclose(out);
        free(x);
        free(initial);
        return 1;
    }
    nlopt_result result = nlopt_set_min_objective(m.opt, benchmark_objective, &m);
    if (result >= 0 && (algorithm == NLOPT_LN_NELDERMEAD || algorithm == NLOPT_GN_DIRECT))
        result = nlopt_set_lower_bounds1(m.opt, -limit);
    if (result >= 0 && (algorithm == NLOPT_LN_NELDERMEAD || algorithm == NLOPT_GN_DIRECT))
        result = nlopt_set_upper_bounds1(m.opt, limit);
    if (result >= 0 && algorithm == NLOPT_LN_NELDERMEAD)
        result = nlopt_set_initial_step1(m.opt, 0.1 * (2.0 * limit));
    if (result >= 0 && algorithm == NLOPT_LD_LBFGS)
        result = nlopt_set_vector_storage(m.opt, 10);
    if (result >= 0)
        result = nlopt_set_maxeval(m.opt, n * budget_per_dimension);
    if (result >= 0)
        result = nlopt_set_stopval(m.opt, 1.0e-6);
    const char *phase = "setup";
    double value = NAN;
    if (result >= 0) {
        phase = "optimize";
        result = nlopt_optimize(m.opt, x, &value);
    }
    double seconds;
    if (m.clock_error || !elapsed(&m.started, &seconds)) {
        fprintf(stderr, "monotonic clock failed\n");
        nlopt_destroy(m.opt);
        fclose(out);
        free(x);
        free(initial);
        return 1;
    }
    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    char initial_step[32];
    snprintf(initial_step, sizeof(initial_step), "%.17g", 0.1 * (2.0 * limit));
    fprintf(out,
            "{\"schema_version\":3,\"problem\":\"%s\",\"algorithm\":\"NLOPT_%s\","
            "\"runtime_version\":\"%d.%d.%d\",\"dimension\":%d,"
            "\"seed\":%" PRIu64 ",\"initialization\":\"%s\","
            "\"budget\":%d,\"target_value\":1e-6,\"scoring_bounds\":%s,"
            "\"solver_bounds\":%s,\"initial_step\":%s,\"vector_storage\":%s,"
            "\"initial\":[",
            problem == ROSENBROCK ? "rosenbrock" : problem == RASTRIGIN ? "rastrigin" :
            problem == BOOTH ? "booth" : "sphere",
            argv[2], major, minor, patch, n, seed, argv[4], n * budget_per_dimension,
            problem_bounds(problem),
            (algorithm == NLOPT_LN_NELDERMEAD || algorithm == NLOPT_GN_DIRECT) ?
                problem_bounds(problem) : "null",
            algorithm == NLOPT_LN_NELDERMEAD ? initial_step : "null",
            algorithm == NLOPT_LD_LBFGS ? "10" : "null");
    for (int i = 0; i < n; ++i)
        fprintf(out, "%s%.17g", i ? "," : "", initial[i]);
    fprintf(out,
            "],\"phase\":\"%s\",\"result\":%d,\"evaluations\":%d,"
            "\"nlopt_evaluations\":%d,\"gradient_calls\":%d,"
            "\"hit_evaluation\":",
            phase, (int)result, m.evaluations, nlopt_get_numevals(m.opt), m.gradients);
    if (m.hit)
        fprintf(out, "%d,\"hit_seconds\":%.17g", m.hit, m.hit_seconds);
    else
        fputs("null,\"hit_seconds\":null", out);
    fputs(",\"target_hits\":[", out);
    int written = 0;
    for (size_t i = 0; i < 3; ++i) {
        if (m.target_evaluations[i]) {
            fprintf(out, "%s{\"target_value\":%.17g,\"evaluation\":%d,\"seconds\":%.17g}",
                    written ? "," : "", targets[i], m.target_evaluations[i],
                    m.target_seconds[i]);
            written = 1;
        }
    }
    fputc(']', out);
    fprintf(out, ",\"hit_within_budget\":%s,\"within_budget_evaluations\":%d,"
            "\"within_budget_seconds\":%.17g",
            m.hit && m.hit <= m.budget ? "true" : "false",
            m.evaluations < m.budget ? m.evaluations : m.budget,
            m.reached_budget ? m.budget_seconds : seconds);
    fputs(",\"best_within_budget\":", out);
    if (m.has_budget_best) {
        fprintf(out, "%.17g,\"best_x_within_budget\":[", m.budget_best_value);
        for (int i = 0; i < n; ++i)
            fprintf(out, "%s%.17g", i ? "," : "", m.budget_best_x[i]);
        fputc(']', out);
    } else {
        fputs("null,\"best_x_within_budget\":null", out);
    }
    fprintf(out, ",\"seconds\":%.17g,\"value\":", seconds);
    if (isfinite(value))
        fprintf(out, "%.17g", value);
    else
        fputs("null", out);
    int finite_x = 1;
    for (int i = 0; i < n; ++i)
        if (!isfinite(x[i]))
            finite_x = 0;
    if (finite_x && strcmp(phase, "optimize") == 0) {
        fputs(",\"x\":[", out);
        for (int i = 0; i < n; ++i)
            fprintf(out, "%s%.17g", i ? "," : "", x[i]);
        fputc(']', out);
    } else {
        fputs(",\"x\":null", out);
    }
    fputs(",\"best_value\":", out);
    if (m.has_best) {
        fprintf(out, "%.17g,\"best_x\":[", m.best_value);
        for (int i = 0; i < n; ++i)
            fprintf(out, "%s%.17g", i ? "," : "", m.best_x[i]);
        fputc(']', out);
    } else {
        fputs("null,\"best_x\":null", out);
    }
    fputs(",\"message\":", out);
    json_string(out, nlopt_get_errmsg(m.opt));
    fputs("}\n", out);
    nlopt_destroy(m.opt);
    free(x);
    free(initial);
    if (fclose(out) != 0) {
        perror("cannot finish benchmark output");
        return 1;
    }
    return result < 0 ? 1 : 0;
}
