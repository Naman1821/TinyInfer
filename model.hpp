#pragma once

#include "tensor.hpp"

#include <vector>

struct KVCache {
    std::vector<Tensor> keys;
    std::vector<Tensor> values;

    void append(const Tensor& key, const Tensor& value);
    Tensor key_matrix() const;
    Tensor value_matrix() const;
};

struct ModelWeights {
    Tensor Wq, Wk, Wv, Wo;
    Tensor W1, W2;
    Tensor gamma1, beta1, gamma2, beta2;
    Tensor embed, vocab;
};

class TransformerBlock {
public:
    TransformerBlock(int d_model, int d_ff, int vocab_size);

    Tensor token_embedding(int token_id) const;
    Tensor attention(const Tensor& input, KVCache& cache) const;
    Tensor ffn(const Tensor& x) const;
    Tensor forward(const Tensor& token_embedding, KVCache& cache) const;
    int sample_greedy(const Tensor& hidden) const;
    std::vector<int> generate(const std::vector<int>& prompt, int num_tokens) const;

private:
    int d_model_;
    int vocab_size_;
    ModelWeights w_;
};
