#define main sphere_bench_main
#include "sphere_bench.c"
#undef main

#include <assert.h>
#include <unistd.h>

static void check_run(const char *path, const char *algorithm)
{
    char *args[] = {
        "sphere_bench", (char *)path, (char *)algorithm,
        "18446744073709551615", "reference-chacha8", "2", "1000",
        "2.0907541542656185", "-0.3407827771038985", NULL
    };
    assert(sphere_bench_main(9, args) == 0);
    FILE *in = fopen(path, "r");
    assert(in != NULL);
    char row[4096];
    assert(fgets(row, sizeof(row), in) != NULL);
    assert(strstr(row, "\"schema_version\":3") != NULL);
    assert(strstr(row, "\"target_hits\":[") != NULL);
    assert(strstr(row, "\"seed\":18446744073709551615") != NULL);
    const char *initial = strstr(row, "\"initial\":[");
    assert(initial != NULL);
    initial += strlen("\"initial\":[");
    char *end;
    assert(strtod(initial, &end) == 2.0907541542656185 && *end == ',');
    assert(strtod(end + 1, &end) == -0.3407827771038985 && *end == ']');
    assert(strstr(row, "\"phase\":\"optimize\"") != NULL);
    if (strcmp(algorithm, "LD_VAR1") == 0 || strcmp(algorithm, "LD_VAR2") == 0)
        assert(strstr(row, "\"solver_bounds\":null,\"initial_step\":null,\"vector_storage\":null") != NULL);
    const char *hit = strstr(row, "\"hit_evaluation\":");
    const char *best = strstr(row, "\"best_value\":");
    assert(hit != NULL && strtol(hit + strlen("\"hit_evaluation\":"), NULL, 10) > 0);
    assert(best != NULL && strtod(best + strlen("\"best_value\":"), NULL) <= 1e-6);
    assert(fclose(in) == 0);
    assert(sphere_bench_main(9, args) == 1);
}

static void check_budget(const char *path)
{
    char *args[] = {
        "sphere_bench", (char *)path, "LN_NELDERMEAD",
        "0000", "benchmark-splitmix64", "1", "1", "5.0", NULL
    };
    assert(sphere_bench_main(8, args) == 0);
    FILE *in = fopen(path, "r");
    assert(in != NULL);
    char row[4096];
    assert(fgets(row, sizeof(row), in) != NULL);
    assert(strstr(row, "\"seed\":0,") != NULL);
    assert(strstr(row, "\"hit_evaluation\":null,\"hit_seconds\":null") != NULL);
    assert(strstr(row, "\"hit_within_budget\":false") != NULL);
    assert(strstr(row, "\"target_hits\":[]") != NULL);
    assert(fclose(in) == 0);
}

static void check_overshoot(const char *path)
{
    char *args[] = {
        "sphere_bench", (char *)path, "LD_LBFGS",
        "0", "benchmark-splitmix64", "2", "1", "2.0", "1.0", NULL
    };
    assert(sphere_bench_main(9, args) == 0);
    FILE *in = fopen(path, "r");
    assert(in != NULL);
    char row[4096];
    assert(fgets(row, sizeof(row), in) != NULL);
    const char *hit = strstr(row, "\"hit_evaluation\":");
    assert(hit != NULL);
    long count = strtol(hit + strlen("\"hit_evaluation\":"), NULL, 10);
    if (count > 2) {
        assert(strstr(row, "\"hit_within_budget\":false") != NULL);
        const char *best = strstr(row, "\"best_within_budget\":");
        assert(best != NULL && strtod(best + strlen("\"best_within_budget\":"), NULL) > 1e-6);
    } else if (count > 0) {
        assert(strstr(row, "\"hit_within_budget\":true") != NULL);
    }
    assert(fclose(in) == 0);
}

static void check_rosenbrock(const char *path, const char *algorithm)
{
    char *args[] = {
        "sphere_bench", (char *)path, (char *)algorithm, "0",
        "reference-chacha8", "2", "1000", "-1.2", "1.0", "--rosenbrock", NULL
    };
    assert(sphere_bench_main(10, args) == 0);
    FILE *in = fopen(path, "r");
    assert(in != NULL);
    char row[4096];
    assert(fgets(row, sizeof(row), in) != NULL);
    assert(strstr(row, "\"problem\":\"rosenbrock\"") != NULL);
    assert(strstr(row, "\"scoring_bounds\":[-3,3]") != NULL);
    if (strcmp(algorithm, "LN_NELDERMEAD") == 0)
        assert(strstr(row, "\"solver_bounds\":[-3,3],\"initial_step\":0.60000000000000009") != NULL);
    assert(strstr(row, "\"phase\":\"optimize\"") != NULL);
    assert(fclose(in) == 0);
}

static void check_rastrigin(const char *path)
{
    char *args[] = {
        "sphere_bench", (char *)path, "LN_NELDERMEAD", "0",
        "reference-chacha8", "2", "100", "0.25", "0.5", "--rastrigin", NULL
    };
    int status = sphere_bench_main(10, args);
    assert(status == 0 || status == 1);
    FILE *in = fopen(path, "r");
    assert(in != NULL);
    char row[4096];
    assert(fgets(row, sizeof(row), in) != NULL);
    assert(strstr(row, "\"problem\":\"rastrigin\"") != NULL);
    assert(strstr(row, "\"scoring_bounds\":[-5.12,5.12]") != NULL);
    assert(strstr(row, "\"solver_bounds\":[-5.12,5.12]") != NULL);
    const char *result = strstr(row, "\"result\":");
    assert(result != NULL);
    long result_code = strtol(result + strlen("\"result\":"), NULL, 10);
    assert((result_code > 0 && status == 0) || (result_code < 0 && status == 1));
    assert(fclose(in) == 0);
}

static void check_booth(const char *path, const char *invalid)
{
    char *args[] = {
        "sphere_bench", (char *)path, "LN_NELDERMEAD", "0",
        "reference-chacha8", "2", "100", "0", "0", "--booth", NULL
    };
    assert(sphere_bench_main(10, args) == 0);
    FILE *in = fopen(path, "r");
    assert(in != NULL);
    char row[4096];
    assert(fgets(row, sizeof(row), in) != NULL);
    assert(strstr(row, "\"problem\":\"booth\"") != NULL);
    assert(strstr(row, "\"scoring_bounds\":[-10,10]") != NULL);
    assert(strstr(row, "\"solver_bounds\":[-10,10],\"initial_step\":2") != NULL);
    const char *best = strstr(row, "\"best_within_budget\":");
    assert(best != NULL && strtod(best + strlen("\"best_within_budget\":"), NULL) < 74.0);
    assert(fclose(in) == 0);
    char *bad_dimension[] = {
        "sphere_bench", (char *)invalid, "GN_DIRECT", "0",
        "box-center", "1", "100", "0", "--booth", NULL
    };
    assert(sphere_bench_main(9, bad_dimension) == 2);
    assert(access(invalid, F_OK) == -1 && errno == ENOENT);
}

static void check_direct(const char *path, const char *rosen_path, const char *invalid)
{
    char *args[] = {
        "sphere_bench", (char *)path, "GN_DIRECT", "0",
        "box-center", "2", "100", "0", "0", NULL
    };
    assert(sphere_bench_main(9, args) == 0);
    FILE *in = fopen(path, "r");
    assert(in != NULL);
    char row[4096];
    assert(fgets(row, sizeof(row), in) != NULL);
    assert(strstr(row, "\"algorithm\":\"NLOPT_GN_DIRECT\"") != NULL);
    assert(strstr(row, "\"initialization\":\"box-center\"") != NULL);
    assert(strstr(row, "\"solver_bounds\":[-5,5],\"initial_step\":null") != NULL);
    assert(strstr(row, "\"initial\":[0,0]") != NULL);
    assert(strstr(row, "\"hit_evaluation\":1") != NULL);
    assert(strstr(row, "\"gradient_calls\":0") != NULL);
    assert(fclose(in) == 0);

    char *rosen_args[] = {
        "sphere_bench", (char *)rosen_path, "GN_DIRECT", "0",
        "box-center", "2", "100", "0", "0", "--rosenbrock", NULL
    };
    assert(sphere_bench_main(10, rosen_args) == 0);
    in = fopen(rosen_path, "r");
    assert(in != NULL);
    assert(fgets(row, sizeof(row), in) != NULL);
    assert(strstr(row, "\"problem\":\"rosenbrock\"") != NULL);
    assert(strstr(row, "\"solver_bounds\":[-3,3]") != NULL);
    const char *best = strstr(row, "\"best_within_budget\":");
    assert(best != NULL && strtod(best + strlen("\"best_within_budget\":"), NULL) < 1.0);
    assert(fclose(in) == 0);

    char *bad_start[] = {
        "sphere_bench", (char *)invalid, "GN_DIRECT", "0",
        "box-center", "2", "100", "0.5", "0", NULL
    };
    assert(sphere_bench_main(9, bad_start) == 2);
    assert(access(invalid, F_OK) == -1 && errno == ENOENT);
    char *bad_initialization[] = {
        "sphere_bench", (char *)invalid, "GN_DIRECT", "0",
        "reference-chacha8", "2", "100", "0", "0", NULL
    };
    assert(sphere_bench_main(9, bad_initialization) == 2);
    assert(access(invalid, F_OK) == -1 && errno == ENOENT);
}

int main(void)
{
    uint64_t seed;
    assert(unsigned_seed("18446744073709551615", &seed));
    assert(seed == UINT64_MAX);
    assert(!unsigned_seed("18446744073709551616", &seed));
    assert(!unsigned_seed("-1", &seed));
    double value;
    assert(!parse_double("nan", &value));
    assert(!parse_double("inf", &value));

    measurements m = { .budget = 1 };
    assert(clock_gettime(CLOCK_MONOTONIC, &m.started) == 0);
    double x[] = { 1.0, 2.0 };
    double gradient[2];
    assert(benchmark_objective(2, x, gradient, &m) == 5.0);
    assert(gradient[0] == 2.0 && gradient[1] == 4.0);
    assert(m.evaluations == 1 && m.gradients == 1);
    assert(m.has_best && m.best_value == 5.0);
    assert(m.has_budget_best && m.budget_best_value == 5.0);
    x[0] = 6.0;
    x[1] = 0.0;
    assert(benchmark_objective(2, x, NULL, &m) == 36.0);
    assert(m.best_value == 5.0 && m.gradients == 1);
    x[0] = 0.0;
    assert(benchmark_objective(2, x, NULL, &m) == 0.0);
    assert(m.hit == 3 && m.hit > m.budget);
    assert(m.reached_budget && m.budget_seconds <= m.hit_seconds);
    assert(m.best_value == 0.0 && m.budget_best_value == 5.0);
    measurements boundary = { 0 };
    double edge[] = { 5.0, -5.0 };
    assert(benchmark_objective(2, edge, gradient, &boundary) == 50.0);
    assert(gradient[0] == 10.0 && gradient[1] == -10.0);
    edge[0] = 5.001;
    edge[1] = 0.0;
    benchmark_objective(2, edge, NULL, &boundary);
    assert(boundary.has_best && boundary.best_value == 50.0);
    measurements multi = { .budget = 4 };
    assert(clock_gettime(CLOCK_MONOTONIC, &multi.started) == 0);
    double point[] = { 0.05, 0.0 };
    benchmark_objective(2, point, NULL, &multi);
    point[0] = 0.005;
    benchmark_objective(2, point, NULL, &multi);
    point[0] = 0.0005;
    benchmark_objective(2, point, NULL, &multi);
    assert(multi.target_evaluations[0] == 1);
    assert(multi.target_evaluations[1] == 2);
    assert(multi.target_evaluations[2] == 3 && multi.hit == 3);
    assert(multi.target_seconds[0] <= multi.target_seconds[1]);
    assert(multi.target_seconds[1] <= multi.target_seconds[2]);
    assert(multi.target_seconds[2] == multi.hit_seconds);
    measurements rosenbrock = { .problem = ROSENBROCK };
    double rpoint[] = { 1.0, 2.0, 3.0 };
    double rgradient[3];
    assert(benchmark_objective(3, rpoint, rgradient, &rosenbrock) == 201.0);
    assert(rgradient[0] == -400.0 && rgradient[1] == 1002.0 && rgradient[2] == -200.0);
    assert(rosenbrock.has_best && rosenbrock.best_value == 201.0);
    double rboundary[] = { -3.0, 3.0 };
    assert(benchmark_objective(2, rboundary, rgradient, &rosenbrock) == 3616.0);
    assert(rgradient[0] == -7208.0 && rgradient[1] == -1200.0);
    measurements rastrigin = { .problem = RASTRIGIN };
    double raspoint[] = { 0.25, 0.5 };
    double rasgradient[2];
    assert(fabs(benchmark_objective(2, raspoint, rasgradient, &rastrigin) - 30.3125) < 1e-12);
    assert(fabs(rasgradient[0] - (0.5 + 20.0 * pi)) < 1e-12);
    assert(fabs(rasgradient[1] - 1.0) < 1e-12);
    measurements booth = { .problem = BOOTH };
    double bpoint[] = { 2.0, -1.0 };
    double bgradient[2];
    assert(benchmark_objective(2, bpoint, bgradient, &booth) == 53.0);
    assert(bgradient[0] == -22.0 && bgradient[1] == -32.0);
    bpoint[0] = 0.0;
    bpoint[1] = 0.0;
    assert(benchmark_objective(2, bpoint, bgradient, &booth) == 74.0);
    assert(bgradient[0] == -34.0 && bgradient[1] == -38.0);

    char dir[] = "/tmp/nlopt4m-sphere-test-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char first[128], second[128], third[128], fourth[128], fifth[128], sixth[128], seventh[128], eighth[128], ninth[128], tenth[128], eleventh[128], twelfth[128], invalid[128];
    assert(snprintf(first, sizeof(first), "%s/lbfgs.jsonl", dir) > 0);
    assert(snprintf(second, sizeof(second), "%s/nelder.jsonl", dir) > 0);
    assert(snprintf(third, sizeof(third), "%s/budget.jsonl", dir) > 0);
    assert(snprintf(fourth, sizeof(fourth), "%s/overshoot.jsonl", dir) > 0);
    assert(snprintf(fifth, sizeof(fifth), "%s/var1.jsonl", dir) > 0);
    assert(snprintf(sixth, sizeof(sixth), "%s/var2.jsonl", dir) > 0);
    assert(snprintf(seventh, sizeof(seventh), "%s/rosen-lbfgs.jsonl", dir) > 0);
    assert(snprintf(eighth, sizeof(eighth), "%s/rosen-nelder.jsonl", dir) > 0);
    assert(snprintf(ninth, sizeof(ninth), "%s/rastrigin.jsonl", dir) > 0);
    assert(snprintf(tenth, sizeof(tenth), "%s/direct.jsonl", dir) > 0);
    assert(snprintf(eleventh, sizeof(eleventh), "%s/direct-rosen.jsonl", dir) > 0);
    assert(snprintf(twelfth, sizeof(twelfth), "%s/booth.jsonl", dir) > 0);
    assert(snprintf(invalid, sizeof(invalid), "%s/invalid.jsonl", dir) > 0);
    check_run(first, "LD_LBFGS");
    check_run(second, "LN_NELDERMEAD");
    check_run(fifth, "LD_VAR1");
    check_run(sixth, "LD_VAR2");
    check_rosenbrock(seventh, "LD_LBFGS");
    check_rosenbrock(eighth, "LN_NELDERMEAD");
    check_rastrigin(ninth);
    check_direct(tenth, eleventh, invalid);
    check_booth(twelfth, invalid);
    check_budget(third);
    check_overshoot(fourth);
    char *bad_args[] = {
        "sphere_bench", invalid, "LD_LBFGS", "0", "reference-chacha8",
        "1", "1", "nan", NULL
    };
    assert(sphere_bench_main(8, bad_args) == 2);
    assert(access(invalid, F_OK) == -1 && errno == ENOENT);
    char *bad_dimension[] = {
        "sphere_bench", invalid, "LD_LBFGS", "0", "reference-chacha8",
        "1", "1", "1.0", "--rosenbrock", NULL
    };
    assert(sphere_bench_main(9, bad_dimension) == 2);
    assert(access(invalid, F_OK) == -1 && errno == ENOENT);
    assert(unlink(first) == 0);
    assert(unlink(second) == 0);
    assert(unlink(third) == 0);
    assert(unlink(fourth) == 0);
    assert(unlink(fifth) == 0);
    assert(unlink(sixth) == 0);
    assert(unlink(seventh) == 0);
    assert(unlink(eighth) == 0);
    assert(unlink(ninth) == 0);
    assert(unlink(tenth) == 0);
    assert(unlink(eleventh) == 0);
    assert(unlink(twelfth) == 0);
    assert(rmdir(dir) == 0);
    return 0;
}
