NVCC ?= nvcc
CXX  ?= g++
CC   ?= gcc

ARCH_FLAGS ?= \
	-gencode arch=compute_75,code=sm_75 \
	-gencode arch=compute_86,code=sm_86 \
	-gencode arch=compute_89,code=sm_89 \
	-gencode arch=compute_120,code=sm_120

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/neb-tess-miner

C_SRCS := \
	src/pow/ref/blake3_min.c \
	src/pow/ref/chacha8.c \
	src/pow/ref/nebhash2.c \
	src/pow/ref/shares.c

C_OBJS := $(patsubst src/pow/ref/%.c,$(BUILD_DIR)/%.o,$(C_SRCS))
CPP_OBJ := $(BUILD_DIR)/main.o

.PHONY: all clean

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/pow/ref/%.c | $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Isrc -c $< -o $@

$(CPP_OBJ): src/main.cpp src/neb_tess_engine.h src/pow/ref/blake3_min.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Isrc -c $< -o $@

$(TARGET): src/neb_tess_engine.cu $(CPP_OBJ) $(C_OBJS) | $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 -Isrc $(ARCH_FLAGS) $< $(CPP_OBJ) $(C_OBJS) -lssl -lcrypto -lpthread -o $@

clean:
	rm -rf $(BUILD_DIR)
