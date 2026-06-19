#include "model.hpp"

#include "ops.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

static Tensor random_tensor(int rows, int cols, float scale, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    Tensor t(rows, cols);
    for (float& v : t.data) v = dist(rng);
    return t;
}

static Tensor ones(int cols) {
    Tensor t(1, cols);
    for (float& v : t.data) v = 1.0f;
    return t;
}

void KVCache::append(const Tensor& key, const Tensor& value) {
    keys.push_back(key);
    values.push_back(value);
}

Tensor KVCache::key_matrix() const {
    if (keys.empty()) return Tensor();
    Tensor out(static_cast<int>(keys.size()), keys[0].cols);
    for (int r = 0; r < static_cast<int>(keys.size()); ++r)
        for (int c = 0; c < keys[0].cols; ++c) out(r, c) = keys[r](0, c);
    return out;
}

Tensor KVCache::value_matrix() const {
    if (values.empty()) return Tensor();
    Tensor out(static_cast<int>(values.size()), values[0].cols);
    for (int r = 0; r < static_cast<int>(values.size()); ++r)
        for (int c = 0; c < values[0].cols; ++c) out(r, c) = values[r](0, c);
    return out;
}

TransformerBlock::TransformerBlock(int d_model, int d_ff, int vocab_size)
    : d_model_(d_model), vocab_size_(vocab_size) {
    std::mt19937 rng(7);
    float s = 1.0f / std::sqrt(static_cast<float>(d_model));
    w_.Wq = random_tensor(d_model, d_model, s, rng);
    w_.Wk = random_tensor(d_model, d_model, s, rng);
    w_.Wv = random_tensor(d_model, d_model, s, rng);
    w_.Wo = random_tensor(d_model, d_model, s, rng);
    w_.W1 = random_tensor(d_model, d_ff, s, rng);
    w_.W2 = random_tensor(d_ff, d_model, s, rng);
    w_.gamma1 = ones(d_model);
    w_.beta1 = Tensor(1, d_model);
    w_.gamma2 = ones(d_model);
    w_.beta2 = Tensor(1, d_model);
    w_.embed = random_tensor(vocab_size, d_model, s, rng);
    w_.vocab = random_tensor(d_model, vocab_size, s, rng);
}

Tensor TransformerBlock::token_embedding(int token_id) const {
    if (token_id < 0 || token_id >= vocab_size_) throw std::out_of_range("bad token id");
    Tensor out(1, d_model_);
    for (int c = 0; c < d_model_; ++c) out(0, c) = w_.embed(token_id, c);
    return out;
}

Tensor TransformerBlock::attention(const Tensor& input, KVCache& cache) const {
    Tensor q = matmul(input, w_.Wq);
    Tensor k = matmul(input, w_.Wk);
    Tensor v = matmul(input, w_.Wv);
    cache.append(k, v);

    Tensor all_k = cache.key_matrix();
    Tensor scores = matmul(q, transpose(all_k));
    float scale = 1.0f / std::sqrt(static_cast<float>(d_model_));
    for (float& s : scores.data) s *= scale;

    Tensor probs = softmax(scores);
    Tensor attended = matmul(probs, cache.value_matrix());
    return matmul(attended, w_.Wo);
}

Tensor TransformerBlock::ffn(const Tensor& x) const {
    return matmul(gelu(matmul(x, w_.W1)), w_.W2);
}

Tensor TransformerBlock::forward(const Tensor& token_embedding, KVCache& cache) const {
    Tensor norm1 = layernorm(token_embedding, w_.gamma1, w_.beta1);
    Tensor with_attention = add(token_embedding, attention(norm1, cache));
    Tensor norm2 = layernorm(with_attention, w_.gamma2, w_.beta2);
    return add(with_attention, ffn(norm2));
}

int TransformerBlock::sample_greedy(const Tensor& hidden) const {
    return argmax(matmul(hidden, w_.vocab));
}

std::vector<int> TransformerBlock::generate(const std::vector<int>& prompt, int num_tokens) const {
    KVCache cache;
    std::vector<int> result = prompt;
    Tensor hidden;
    for (int id : prompt) hidden = forward(token_embedding(id), cache);
    int current = prompt.empty() ? 0 : sample_greedy(hidden);
    for (int i = 0; i < num_tokens; ++i) {
        hidden = forward(token_embedding(current), cache);
        result.push_back(current);
        current = sample_greedy(hidden);
    }
    return result;
}
