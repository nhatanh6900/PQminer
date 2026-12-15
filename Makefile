NVCC ?= nvcc
CXX  ?= g++
CC   ?= gcc

ARCH_FLAGS ?= \
	-gencode arch=compute_75,code=sm_75 \
	-gencode arch=compute_86,code=sm_86 \
	-gencode arch=compute_89,code=sm_89 \
	-gencode arch=compute_120,code=sm_120

BUILD_DIR       := build
TARGET          := $(BUILD_DIR)/neb-tess-miner
COMBINED_TARGET := $(BUILD_DIR)/neb-combined-miner
TEST_TARGET     := $(BUILD_DIR)/test-combined-ref

C_SRCS := \
	src/pow/ref/blake3_min.c \
	src/pow/ref/chacha8.c \
	src/pow/ref/nebhash2.c \
	src/pow/ref/shares.c

C_OBJS        := $(patsubst src/pow/ref/%.c,$(BUILD_DIR)/%.o,$(C_SRCS))
CPP_OBJ       := $(BUILD_DIR)/main.o
COMB_CPP_OBJ  := $(BUILD_DIR)/main_combined.o
TEST_CPP_OBJ  := $(BUILD_DIR)/test_combined_ref.o
COMB_CU_OBJ   := $(BUILD_DIR)/neb_combined_engine.o

.PHONY: all combined test clean

all: $(TARGET) $(COMBINED_TARGET)

combined: $(COMBINED_TARGET)

test: $(TEST_TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/pow/ref/%.c | $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Isrc -c $< -o $@

$(CPP_OBJ): src/main.cpp src/pearl_workers_linux.h src/neb_tess_engine.h src/pow/ref/blake3_min.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Isrc -c $< -o $@

$(COMB_CPP_OBJ): src/main_combined.cpp src/pearl_workers_linux.h src/neb_combined_engine.h src/pow/ref/blake3_min.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Isrc -c $< -o $@

$(TEST_CPP_OBJ): src/test_combined_ref.cpp src/neb_combined_engine.h src/pow/ref/nebhash2.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Isrc -c $< -o $@

$(COMB_CU_OBJ): src/neb_combined_engine.cu src/neb_combined_engine.h src/neb_ie3_common.h | $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 -Isrc $(ARCH_FLAGS) -c $< -o $@

$(TARGET): src/neb_tess_engine.cu $(CPP_OBJ) $(C_OBJS) | $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 -Isrc $(ARCH_FLAGS) $< $(CPP_OBJ) $(C_OBJS) -lssl -lcrypto -lpthread -o $@

$(COMBINED_TARGET): $(COMB_CU_OBJ) $(COMB_CPP_OBJ) $(C_OBJS) | $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 $(ARCH_FLAGS) $^ -lssl -lcrypto -lpthread -o $@

$(TEST_TARGET): $(COMB_CU_OBJ) $(TEST_CPP_OBJ) $(C_OBJS) | $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 $(ARCH_FLAGS) $^ -lpthread -o $@

clean:
	rm -rf $(BUILD_DIR)

.PHONY: test-cpu
test-cpu: $(BUILD_DIR)/test-worker
	python3 -m unittest discover -s scripts
	python3 scripts/neb_solo_bridge.py --selftest
	$(BUILD_DIR)/test-worker

$(BUILD_DIR)/test-worker: tests/test_worker_scope.cpp src/pearl_workers_linux.h | $(BUILD_DIR)
	$(CXX) -std=c++17 -Wall -Wextra -Isrc $< -o $@

.PHONY: test-gpu-smoke
test-gpu-smoke: $(TEST_TARGET) $(COMBINED_TARGET)
	$(COMBINED_TARGET) --test-late-snipe
	$(TEST_TARGET) --gpu-smoke
