#pragma once

#include "tensor.hpp"

Tensor matmul(const Tensor& a, const Tensor& b);
Tensor matmul_tiled(const Tensor& a, const Tensor& b, int tile_size);
Tensor softmax(const Tensor& x);
Tensor layernorm(const Tensor& x, const Tensor& gamma, const Tensor& beta);
Tensor gelu(const Tensor& x);
Tensor add(const Tensor& a, const Tensor& b);
Tensor transpose(const Tensor& x);
int argmax(const Tensor& x);
