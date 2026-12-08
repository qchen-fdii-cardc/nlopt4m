#include <assert.h>
#include <math.h>
#include <stdlib.h>

#include "nlopt-util.h"

int main(void)
{
    const unsigned n = 3;
    const double x[] = {1, -2, 3};
    const double lower[] = {-4, -10, -6};
    const double upper[] = {5, 4, 9};
    const double steps[] = {2, -1, 0.5};
    const double tolerance[] = {0.1, 0.2, 0.15};
    const double expected_scales[] = {1, -0.5, 0.25};
    const double expected_point[] = {1, 4, 12};
    const double expected_lower[] = {-4, -8, -24};
    const double expected_upper[] = {5, 20, 36};
    double point[3], lo[3], hi[3];
    double *scales = nlopt_compute_rescaling(n, steps);
    assert(scales != NULL);
    nlopt_rescale(n, scales, x, point);
    nlopt_rescale(n, scales, lower, lo);
    nlopt_rescale(n, scales, upper, hi);
    nlopt_reorder_bounds(n, lo, hi);
    const double radius = fabs(steps[0] / scales[0]);
    double final_radius = 0.01 * radius;
    for (unsigned i = 0; i < n; ++i) {
        assert(scales[i] == expected_scales[i]);
        assert(point[i] == expected_point[i]);
        assert(lo[i] == expected_lower[i]);
        assert(hi[i] == expected_upper[i]);
        const double t = tolerance[i] / fabs(scales[i]);
        if (final_radius < t) final_radius = t;
    }
    assert(radius == 2);
    assert(final_radius == 0.6);
    free(scales);
    return 0;
}
