#pragma once

#include <string>
#include <vector>

class Tokenizer {
public:
    Tokenizer();

    std::vector<int> encode(const std::string& text) const;
    std::string decode(int id) const;
    int vocab_size() const;

private:
    std::vector<std::string> vocab_;
};
