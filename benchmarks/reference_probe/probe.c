#include <nlopt.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double sphere(unsigned n, const double *x, double *gradient, void *data)
{
    double value = 0.0;
    (void)data;
    for (unsigned i = 0; i < n; ++i) {
        value += x[i] * x[i];
        if (gradient != NULL)
            gradient[i] = 2.0 * x[i];
    }
    return value;
}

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

static int probe(FILE *out, nlopt_algorithm algorithm, int major, int minor,
                 int patch)
{
    const char *name = nlopt_algorithm_to_string(algorithm);
    nlopt_opt opt = nlopt_create(algorithm, 2);
    nlopt_opt local = NULL;
    nlopt_result result;
    double x[2] = { 1.0, 1.0 };
    double value = NAN;

    if (name == NULL || opt == NULL) {
        fprintf(stderr, "cannot create algorithm %d\n", (int)algorithm);
        nlopt_destroy(opt);
        return 0;
    }
    if (strncmp(name, "NLOPT_", 6) == 0)
        name += 6;

    result = nlopt_set_min_objective(opt, sphere, NULL);
    if (result >= 0)
        result = nlopt_set_lower_bounds1(opt, -2.0);
    if (result >= 0)
        result = nlopt_set_upper_bounds1(opt, 2.0);
    if (result >= 0)
        result = nlopt_set_maxeval(opt, 100);
    if (result >= 0)
        result = nlopt_set_maxtime(opt, 2.0);
    if (result >= 0)
        result = nlopt_set_stopval(opt, 1.0e-6);
    if (result >= 0 && uses_subsidiary(algorithm)) {
        local = nlopt_create(NLOPT_LN_COBYLA, 2);
        if (local == NULL) {
            fprintf(stderr, "cannot create subsidiary optimizer\n");
            nlopt_destroy(opt);
            return 0;
        }
        result = nlopt_set_maxeval(local, 100);
        if (result >= 0)
            result = nlopt_set_local_optimizer(opt, local);
        nlopt_destroy(local);
    }

    const char *phase = "setup";
    if (result >= 0) {
        phase = "optimize";
        nlopt_srand(42);
        result = nlopt_optimize(opt, x, &value);
    }

    fputs("{\"algorithm\":\"NLOPT_", out);
    fputs(name, out);
    fprintf(out,
            "\",\"runtime_version\":\"%d.%d.%d\","
            "\"dimension\":2,\"seed\":42,\"maxeval\":100,"
            "\"maxtime_seconds\":2,\"initial\":[1,1],"
            "\"lower\":[-2,-2],\"upper\":[2,2],\"stopval\":1e-6,"
            "\"local_optimizer\":",
            major, minor, patch);
    json_string(out, uses_subsidiary(algorithm) ? "NLOPT_LN_COBYLA" : NULL);
    fputs(",\"phase\":", out);
    json_string(out, phase);
    fprintf(out, ",\"result\":%d,\"evaluations\":%d,\"value\":",
            (int)result, nlopt_get_numevals(opt));
    if (isfinite(value))
        fprintf(out, "%.17g", value);
    else
        fputs("null", out);
    fputs(",\"message\":", out);
    json_string(out, nlopt_get_errmsg(opt));
    fputs("}\n", out);
    nlopt_destroy(opt);
    return !ferror(out);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s NEW_OUTPUT.jsonl\n", argv[0]);
        return 2;
    }
    FILE *out = fopen(argv[1], "wx");
    if (out == NULL) {
        perror("cannot create probe output");
        return 1;
    }
    int major, minor, patch;
    nlopt_version(&major, &minor, &patch);
    for (int i = 0; i < (int)NLOPT_NUM_ALGORITHMS; ++i) {
        if (!probe(out, (nlopt_algorithm)i, major, minor, patch)) {
            fprintf(stderr, "probe failed; output may be incomplete\n");
            fclose(out);
            return 1;
        }
    }
    if (fclose(out) != 0) {
        perror("cannot finish probe output");
        return 1;
    }
    return 0;
}
