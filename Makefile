CXX        = g++-15
CLANGXX    = clang++
CXXFLAGS   = -O2 -std=c++17 -fopenmp
XCODE_DEV  = /Applications/Xcode.app/Contents/Developer
XCRUN      = DEVELOPER_DIR=$(XCODE_DEV) xcrun

CPU_TARGET   = matrix_mult
METAL_TARGET = metal_matrix_mult
METALLIB     = metal_shaders.metallib

.PHONY: all cpu metal clean

all: cpu metal

cpu: $(CPU_TARGET)

$(CPU_TARGET): final_matrix_mult.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# --- Metal build pipeline ---
# 1. Compile .metal -> AIR (Metal intermediate representation)
# 2. Link AIR -> .metallib
# 3. Compile Objective-C++ host, link Metal + Foundation frameworks
metal_shaders.air: metal_shaders.metal
	$(XCRUN) -sdk macosx metal -c $< -o $@

$(METALLIB): metal_shaders.air
	$(XCRUN) -sdk macosx metallib $< -o $@
	rm -f metal_shaders.air

metal: $(METAL_TARGET)

$(METAL_TARGET): metal_matrix_mult.mm $(METALLIB)
	$(CLANGXX) -std=c++17 -O2 \
		-framework Metal -framework Foundation \
		-o $@ metal_matrix_mult.mm

clean:
	rm -f $(CPU_TARGET) $(METAL_TARGET) $(METALLIB) metal_shaders.air \
		results.csv metal_results.csv
