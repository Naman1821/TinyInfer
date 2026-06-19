#pragma once

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

class Tensor {
public:
    int rows = 0;
    int cols = 0;
    std::vector<float> data;

    Tensor() = default;

    Tensor(int r, int c, float value = 0.0f) : rows(r), cols(c), data(r * c, value) {
        if (r < 0 || c < 0) throw std::invalid_argument("negative tensor shape");
    }

    float& operator()(int r, int c) {
        return data.at(static_cast<size_t>(r * cols + c));
    }

    float operator()(int r, int c) const {
        return data.at(static_cast<size_t>(r * cols + c));
    }

    void print(int max_rows = 4, int max_cols = 8) const {
        int shown_rows = std::min(rows, max_rows);
        int shown_cols = std::min(cols, max_cols);
        for (int r = 0; r < shown_rows; ++r) {
            for (int c = 0; c < shown_cols; ++c) {
                std::cout << std::fixed << std::setprecision(3)
                          << std::setw(8) << (*this)(r, c) << " ";
            }
            if (cols > shown_cols) std::cout << "...";
            std::cout << "\n";
        }
        if (rows > shown_rows) std::cout << "...\n";
    }
};
