#define main nlopt_probe_main
#include "probe.c"
#undef main

#include <assert.h>
#include <string.h>

int main(void)
{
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
    return 0;
}
