ROOT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR := $(ROOT_DIR)/build
CMAKE_PRESET := default

.PHONY: configure build test lint clean

configure:
	cd $(ROOT_DIR) && cmake --preset $(CMAKE_PRESET)

build: configure
	cmake --build $(BUILD_DIR)

test: build
	cd $(BUILD_DIR) && ctest --output-on-failure

lint:
	cd $(ROOT_DIR) && cmake -S . -B build \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_CUDA_ARCHITECTURES=50 \
		-DCMAKE_CXX_FLAGS=-Wall\ -Wextra\ -Wpedantic\ -Werror \
		-DCMAKE_CUDA_FLAGS=-Xcompiler=-Wall,-Wextra,-Werror
	cmake --build $(BUILD_DIR)

clean:
	cmake --build $(BUILD_DIR) --target clean
