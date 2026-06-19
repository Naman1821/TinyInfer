# TinyInfer

TinyInfer is a minimal C++17 LLM inference engine built with only the C++ standard library. It implements a tiny Transformer-style block, custom tensor operations, KV-cache based autoregressive generation, a toy tokenizer, tests, and a naive vs tiled matrix multiplication benchmark. The weights are randomly initialized, so the generated text is not meaningful; the goal is to show the inference architecture clearly.

![TinyInfer demo output](assets/demo-output.png)

## Features

- Dependency-free C++17 implementation
- Small `Tensor` class backed by `std::vector<float>`
- Naive and tiled matrix multiplication
- Row-wise softmax, layer norm, GELU, residual connections
- Tiny Transformer block with Q/K/V attention and FFN
- Working KV-cache for incremental token generation
- Hardcoded demo tokenizer with about 50 English words
- Simple assert-based tests for core ops

## Architecture

```text
prompt text
    |
tokenizer -> token ids
    |
embedding
    |
layernorm
    |
Q/K/V projections ---- append K,V to KV-cache
    |                              |
    |                              v
    +---- attention over cached keys/values
                                   |
residual <-------------------------+
    |
layernorm -> W1 -> GELU -> W2
    |
residual
    |
vocab projection -> greedy argmax -> next token
```

## Project Structure

```text
main.cpp          demo generation and matmul benchmark
tensor.hpp        tiny 2D tensor wrapper
ops.hpp/cpp       matmul, softmax, layernorm, GELU helpers
model.hpp/cpp     Transformer block and KV-cache
tokenizer.hpp/cpp toy word tokenizer
test_ops.cpp      assert-based operation tests
Makefile          build, test, and clean targets
```

## Build And Run

```sh
make
./tinyinfer
```

Run tests:

```sh
make test
```

Clean generated binaries:

```sh
make clean
```

## Verified Output

```text
PASS: ops tests

tinyinfer demo (64 dims, 4 heads)
Generated: the cat hello hello was was sky hello hello was and sky hello runs music was moon and and and runs child

Matmul 256x256 naive: 15.5093 ms
Matmul 256x256 tiled: 5.68592 ms
```

Timings vary by CPU, compiler, and system load.

## KV-Cache

The KV-cache stores key and value tensors for tokens already processed. During generation, TinyInfer computes K/V only for the new token, appends them to the cache, and attends over the cached history. This avoids recomputing projections for old tokens.

## Benchmark

The benchmark multiplies two 256x256 matrices with both naive and tiled loops. The tiled version uses tile size 32 to improve cache locality and was about 2.7x faster in the verified run above.

## Note

TinyInfer is an educational systems project, not a trained language model. It is useful for understanding the moving parts of Transformer inference without hiding the math behind external libraries.
