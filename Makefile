CXX      = g++
CXXFLAGS = -O2 -std=c++17 -fopenmp
TARGET   = matrix_mult
SRC      = final_matrix_mult.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

clean:
	rm -f $(TARGET) results.csv
