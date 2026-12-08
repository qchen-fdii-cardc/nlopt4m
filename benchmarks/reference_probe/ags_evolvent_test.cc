#include <cassert>

void mapd(double x, int m, double *y, int n, int key);

int main()
{
    const double points[] = {0.0, 0.0625, 0.25, 0.5, 0.75, 0.9375, 1.0};
    const double expected[2][7][3] = {
        {
            {0.0625, 0.0625, 0.0}, {0.3125, 0.0625, 0.0},
            {0.0625, 0.5625, 0.0}, {0.5625, 0.5625, 0.0},
            {0.9375, 0.4375, 0.0}, {0.8125, 0.0625, 0.0},
            {0.9375, 0.0625, 0.0},
        },
        {
            {0.0625, 0.0625, 0.0625}, {0.1875, 0.4375, 0.3125},
            {0.0625, 0.5625, 0.5625}, {0.5625, 0.9375, 0.4375},
            {0.9375, 0.4375, 0.5625}, {0.8125, 0.4375, 0.1875},
            {0.9375, 0.0625, 0.0625},
        },
    };
    for (int dimension = 2; dimension <= 3; ++dimension) {
        for (int j = 0; j < 7; ++j) {
            double y[3] = {0.0, 0.0, 0.0};
            mapd(points[j], 3, y, dimension, 1);
            for (int i = 0; i < dimension; ++i)
                assert(y[i] + 0.5 == expected[dimension - 2][j][i]);
        }
    }
}
