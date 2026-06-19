#include "model.hpp"
#include "ops.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <iostream>

static Tensor make_matrix(int n) {
    Tensor t(n, n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) t(r, c) = static_cast<float>((r + c) % 17) / 17.0f;
    return t;
}

template <typename Fn>
static double time_ms(Fn fn) {
    auto start = std::chrono::high_resolution_clock::now();
    volatile float keep = fn()(0, 0);
    (void)keep;
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

int main() {
    const int d_model = 64;
    const int n_heads = 4;
    const int d_ff = 128;

    Tokenizer tok;
    TransformerBlock model(d_model, d_ff, tok.vocab_size());
    std::vector<int> prompt = tok.encode("the cat");
    std::vector<int> ids = model.generate(prompt, 20);

    std::cout << "tinyinfer demo (" << d_model << " dims, " << n_heads << " heads)\n";
    std::cout << "Generated: ";
    for (int id : ids) std::cout << tok.decode(id) << " ";
    std::cout << "\n\n";

    Tensor a = make_matrix(256);
    Tensor b = make_matrix(256);
    double naive = time_ms([&] { return matmul(a, b); });
    double tiled = time_ms([&] { return matmul_tiled(a, b, 32); });
    std::cout << "Matmul 256x256 naive: " << naive << " ms\n";
    std::cout << "Matmul 256x256 tiled: " << tiled << " ms\n";
    return 0;
}
