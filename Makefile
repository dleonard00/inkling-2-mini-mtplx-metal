CXX      = clang++
OBJCXX   = clang++

CXXFLAGS    = -O3 -std=c++20 -arch arm64 -DACCELERATE_NEW_LAPACK -I native -I src -I include
OBJCXXFLAGS = -O3 -std=c++20 -fobjc-arc -arch arm64 -I native
LDFLAGS     = -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/libinkling2_mini_metal.dylib build/inkling2-mini-test build/inkling2-mtplx-http build/inkling2_mtplx.metallib
dylib: build/libinkling2_mini_metal.dylib
test: build/inkling2-mini-test
http: build/inkling2-mtplx-http
metallib: build/inkling2_mtplx.metallib

build/inkling2_mtplx.air: metal/kernels_inkling2.metal metal/common.metal | build
	xcrun -sdk macosx metal -std=metal4.0 -O3 -ffast-math -c $< -o $@

build/inkling2_mtplx.metallib: build/inkling2_mtplx.air
	xcrun -sdk macosx metallib $< -o $@

build:
	mkdir -p build

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/libinkling2_mini_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/inkling2-mini-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/http_server.o: src/http_server.cpp src/bpe_detok.hpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h include/mm_sidecar_client.hpp | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/inkling2-mtplx-http: build/http_server.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
