#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

Tokenizer::Tokenizer()
    : vocab_({"<unk>", "the", "a", "cat", "dog", "runs", "walks", "sits", "on", "under",
              "near", "tree", "house", "small", "big", "red", "blue", "green", "quick",
              "slow", "happy", "sad", "man", "woman", "child", "bird", "fish", "sun",
              "moon", "sky", "water", "food", "music", "book", "car", "road", "city",
              "field", "and", "or", "is", "are", "was", "will", "can", "make", "see",
              "know", "think", "hello", "world", "today"}) {}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::string clean;
    for (char ch : text) {
        unsigned char u = static_cast<unsigned char>(ch);
        clean += std::isalnum(u) ? static_cast<char>(std::tolower(u)) : ' ';
    }
    std::istringstream in(clean);
    std::vector<int> ids;
    std::string word;
    while (in >> word) {
        auto it = std::find(vocab_.begin(), vocab_.end(), word);
        ids.push_back(it == vocab_.end() ? 0 : static_cast<int>(it - vocab_.begin()));
    }
    return ids;
}

std::string Tokenizer::decode(int id) const {
    if (id < 0 || id >= static_cast<int>(vocab_.size())) return "<unk>";
    return vocab_[static_cast<size_t>(id)];
}

int Tokenizer::vocab_size() const {
    return static_cast<int>(vocab_.size());
}
