CXX := g++
CXXFLAGS := -O2 -std=c++17 -Wall

APP := tinyinfer
TEST := test_ops
COMMON := ops.cpp

all: $(APP)

$(APP): main.cpp model.cpp tokenizer.cpp $(COMMON) tensor.hpp ops.hpp model.hpp tokenizer.hpp
	$(CXX) $(CXXFLAGS) main.cpp model.cpp tokenizer.cpp $(COMMON) -o $(APP)

$(TEST): test_ops.cpp $(COMMON) tensor.hpp ops.hpp
	$(CXX) $(CXXFLAGS) test_ops.cpp $(COMMON) -o $(TEST)

test: $(TEST)
	./$(TEST)

clean:
	rm -f $(APP) $(TEST)

.PHONY: all test clean
