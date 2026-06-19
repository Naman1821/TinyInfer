#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

static void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    require(a.cols == b.rows, "matmul shape mismatch");
    Tensor out(a.rows, b.cols);
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < b.cols; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < a.cols; ++k) sum += a(i, k) * b(k, j);
            out(i, j) = sum;
        }
    }
    return out;
}

Tensor matmul_tiled(const Tensor& a, const Tensor& b, int tile_size) {
    require(a.cols == b.rows, "matmul_tiled shape mismatch");
    require(tile_size > 0, "tile_size must be positive");
    Tensor out(a.rows, b.cols);
    for (int ii = 0; ii < a.rows; ii += tile_size) {
        for (int kk = 0; kk < a.cols; kk += tile_size) {
            for (int jj = 0; jj < b.cols; jj += tile_size) {
                int imax = std::min(ii + tile_size, a.rows);
                int kmax = std::min(kk + tile_size, a.cols);
                int jmax = std::min(jj + tile_size, b.cols);
                for (int i = ii; i < imax; ++i) {
                    for (int k = kk; k < kmax; ++k) {
                        float av = a(i, k);
                        for (int j = jj; j < jmax; ++j) out(i, j) += av * b(k, j);
                    }
                }
            }
        }
    }
    return out;
}

Tensor softmax(const Tensor& x) {
    Tensor out(x.rows, x.cols);
    for (int r = 0; r < x.rows; ++r) {
        float max_v = x(r, 0);
        for (int c = 1; c < x.cols; ++c) max_v = std::max(max_v, x(r, c));
        float sum = 0.0f;
        for (int c = 0; c < x.cols; ++c) {
            out(r, c) = std::exp(x(r, c) - max_v);
            sum += out(r, c);
        }
        for (int c = 0; c < x.cols; ++c) out(r, c) /= sum;
    }
    return out;
}

Tensor layernorm(const Tensor& x, const Tensor& gamma, const Tensor& beta) {
    require(gamma.rows == 1 && beta.rows == 1 && gamma.cols == x.cols &&
            beta.cols == x.cols, "layernorm shape mismatch");
    Tensor out(x.rows, x.cols);
    for (int r = 0; r < x.rows; ++r) {
        float mean = 0.0f;
        for (int c = 0; c < x.cols; ++c) mean += x(r, c);
        mean /= static_cast<float>(x.cols);
        float var = 0.0f;
        for (int c = 0; c < x.cols; ++c) {
            float d = x(r, c) - mean;
            var += d * d;
        }
        float inv_std = 1.0f / std::sqrt(var / x.cols + 1e-5f);
        for (int c = 0; c < x.cols; ++c) {
            out(r, c) = (x(r, c) - mean) * inv_std * gamma(0, c) + beta(0, c);
        }
    }
    return out;
}

Tensor gelu(const Tensor& x) {
    Tensor out(x.rows, x.cols);
    const float k = std::sqrt(2.0f / 3.1415926535f);
    for (int i = 0; i < static_cast<int>(x.data.size()); ++i) {
        float v = x.data[static_cast<size_t>(i)];
        out.data[static_cast<size_t>(i)] =
            0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
    }
    return out;
}

Tensor add(const Tensor& a, const Tensor& b) {
    require(a.rows == b.rows && a.cols == b.cols, "add shape mismatch");
    Tensor out(a.rows, a.cols);
    for (int i = 0; i < static_cast<int>(a.data.size()); ++i) out.data[i] = a.data[i] + b.data[i];
    return out;
}

Tensor transpose(const Tensor& x) {
    Tensor out(x.cols, x.rows);
    for (int r = 0; r < x.rows; ++r)
        for (int c = 0; c < x.cols; ++c) out(c, r) = x(r, c);
    return out;
}

int argmax(const Tensor& x) {
    return static_cast<int>(std::max_element(x.data.begin(), x.data.end()) - x.data.begin());
}
