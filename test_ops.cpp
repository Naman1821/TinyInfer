#include "ops.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

static bool close(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) < eps;
}

static void test_matmul() {
    Tensor a(2, 2), b(2, 2);
    a(0, 0) = 1; a(0, 1) = 2; a(1, 0) = 3; a(1, 1) = 4;
    b(0, 0) = 5; b(0, 1) = 6; b(1, 0) = 7; b(1, 1) = 8;
    Tensor c = matmul(a, b);
    assert(close(c(0, 0), 19) && close(c(0, 1), 22));
    assert(close(c(1, 0), 43) && close(c(1, 1), 50));
}

static void test_softmax() {
    Tensor x(2, 3);
    x(0, 0) = 1; x(0, 1) = 2; x(0, 2) = 3;
    x(1, 0) = 3; x(1, 1) = 2; x(1, 2) = 1;
    Tensor y = softmax(x);
    for (int r = 0; r < y.rows; ++r) {
        float sum = 0.0f;
        for (int c = 0; c < y.cols; ++c) sum += y(r, c);
        assert(close(sum, 1.0f));
    }
}

static void test_layernorm() {
    Tensor x(1, 3), gamma(1, 3, 1.0f), beta(1, 3);
    x(0, 0) = 1; x(0, 1) = 2; x(0, 2) = 3;
    Tensor y = layernorm(x, gamma, beta);
    float mean = (y(0, 0) + y(0, 1) + y(0, 2)) / 3.0f;
    float var = 0.0f;
    for (int c = 0; c < 3; ++c) var += (y(0, c) - mean) * (y(0, c) - mean);
    assert(close(mean, 0.0f));
    assert(close(std::sqrt(var / 3.0f), 1.0f, 1e-3f));
}

static void test_gelu() {
    Tensor x(1, 2);
    x(0, 0) = 0.0f;
    x(0, 1) = 5.0f;
    Tensor y = gelu(x);
    assert(close(y(0, 0), 0.0f));
    assert(y(0, 1) > 4.99f);
}

int main() {
    test_matmul();
    test_softmax();
    test_layernorm();
    test_gelu();
    std::cout << "PASS: ops tests\n";
    return 0;
}
