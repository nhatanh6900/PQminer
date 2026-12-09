NVCC     ?= /usr/local/cuda/bin/nvcc
CXX      ?= g++
BUILD    := build

# Multi-arch targets: Turing (RTX 2080/2080S/2080 Ti), Ampere (RTX 3070/3090),
# Ada (RTX 4060 Ti/4090), Blackwell (RTX 5060/5070 Ti/5080/5090).
GENCODE  ?= -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_86,code=sm_86 \
            -gencode arch=compute_89,code=sm_89 \
            -gencode arch=compute_120a,code=sm_120a

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -Isrc -pthread
NVCCFLAGS:= -O3 -std=c++17 $(GENCODE) -Isrc --expt-relaxed-constexpr
ifeq ($(PTXAS_V),1)
NVCCFLAGS += -Xptxas -v
endif

LDFLAGS  := -L/usr/local/cuda/lib64 -lcudart_static -lssl -lcrypto -ldl -lrt -lpthread

CORE_OBJS := $(BUILD)/pearl_blake3.o $(BUILD)/pearl_core.o $(BUILD)/stratum_client.o $(BUILD)/control_server.o $(BUILD)/nvml_monitor.o
GPU_OBJS  := $(BUILD)/pearl_kernels.o

.PHONY: all test clean

all: $(BUILD)/pqminer-v3-hop $(BUILD)/test-pearl-v3-hop

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/pearl_blake3.o: src/pearl_blake3.cpp src/pearl_blake3.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/pearl_core.o: src/pearl_core.cpp src/pearl_core.h src/pearl_blake3.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/stratum_client.o: src/stratum_client.cpp src/stratum_client.h src/pearl_core.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/control_server.o: src/control_server.cpp src/control_server.h src/stratum_client.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/nvml_monitor.o: src/nvml_monitor.cpp src/nvml_monitor.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.cpp src/pearl_gpu.h src/pearl_core.h src/stratum_client.h src/control_server.h src/nvml_monitor.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/pearl_kernels.o: src/pearl_kernels.cu src/pearl_gpu.h src/pearl_core.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/pqminer-v3-hop: $(CORE_OBJS) $(GPU_OBJS) $(BUILD)/main.o
	$(NVCC) $(GENCODE) $^ -o $@ $(LDFLAGS)

$(BUILD)/test-pearl-v3-hop: $(CORE_OBJS) tests/test_pearl_v3_hop.cpp
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) tests/test_pearl_v3_hop.cpp -o $@ -lssl -lcrypto -ldl -pthread

test: $(BUILD)/test-pearl-v3-hop
	./$(BUILD)/test-pearl-v3-hop

clean:
	rm -rf $(BUILD)
