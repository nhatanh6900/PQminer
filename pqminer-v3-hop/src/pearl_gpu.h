#pragma once

#include "pearl_core.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pearl {

struct GpuCandidate {
    uint32_t row;
    uint32_t col;
    uint32_t hash[8];
};

struct GpuInfo {
    int ordinal = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    size_t l2_bytes = 0;
    size_t l2_persist_max_bytes = 0;
    size_t total_mem_bytes = 0;
    std::string pci_bus_id;
};

enum class KernelBackend {
    SM120_TMA_G16 = 0, // Blackwell sm_120a: warp-specialized TMA (L2::evict_first B') + IMMA m16n8k32 + PerThread8x24 + d_abort
    SM80_CPASYNC  = 1, // Ampere/Ada sm_86/sm_89: cp.async + IMMA m16n8k32 + Default16x16 + d_abort
    SM75_TURING   = 2, // Turing sm_75: vectorized smem + IMMA m8n8k16 + Default16x16 + d_abort
};

struct GpuProfile {
    int k = 2048;
    int m = 9216;
    int n = 130560;
    KernelBackend backend = KernelBackend::SM120_TMA_G16;
    std::string source;
};

struct AttemptResult {
    uint64_t nonce = 0;
    std::array<uint8_t, 32> a_seed{};
    std::vector<GpuCandidate> candidates;
    uint32_t overflow = 0;
    uint32_t tiles_done = 0;
    uint64_t macs_done = 0;
    bool aborted = false;
};

struct PendingAttempt {
    int slot_index = -1;
    uint64_t nonce = 0;
    std::array<uint8_t, 32> a_seed{};
    uint64_t job_seq = 0;
};

std::vector<GpuInfo> enumerate_gpus();
GpuProfile resolve_gpu_profile(const GpuInfo &info, int opt_k = 0, int opt_m = 0, int opt_n = 0,
                               int force_backend = -1);
const char *backend_name(KernelBackend b);

class PearlGpu {
public:
    static constexpr int MAX_CANDIDATES = 64;
    static constexpr int8_t SIGNAL = PearlPow::CONSTANT64; // 64 (0x40): enables borrow-free SWAR expansion

    // l2_persist_mode: -1=auto (disabled on sm_120 >=48 MiB L2), 0=off, 1=force on
    PearlGpu(int device_id, const GpuProfile &prof, bool blocking_sync = true, int l2_persist_mode = -1);
    ~PearlGpu();

    PearlGpu(const PearlGpu &) = delete;
    PearlGpu &operator=(const PearlGpu &) = delete;

    const GpuInfo &info() const { return info_; }
    const GpuProfile &profile() const { return prof_; }
    int search_m() const { return prof_.m; }
    int logical_m() const { return prof_.m + 1; } // logicalM = searchM + 1 (last row is dedicated nonce row)
    const PearlConfig &config() const { return config_; }
    size_t l2_persist_bytes() const { return l2_persist_bytes_; }
    bool double_buffered_a() const { return double_buffered_a_; }
    uint64_t macs_per_full_attempt() const {
        return static_cast<uint64_t>(prof_.m) * static_cast<uint64_t>(prof_.n) * static_cast<uint64_t>(prof_.k);
    }
    uint64_t macs_per_cta_tile() const;
    bool pipelined() const { return double_buffered_a_ || prof_.backend == KernelBackend::SM120_TMA_G16; }

    // Ultra-low-latency zero-copy GPU abort control (safe to call from ANY thread!)
    void set_abort(bool abort_flag);
    bool is_abort_set() const;

    // Prepare Merkle trees + B' noised matrix for a new 76-byte block header.
    // Returns true if completed cleanly, false if aborted mid-way by d_abort (has_job() becomes false).
    bool set_job(const uint8_t header76[76], uint64_t job_seq = 0);
    bool has_job() const { return has_job_; }
    uint64_t current_job_seq() const { return current_job_seq_; }
    const std::array<uint8_t, 32> &job_key() const { return job_key_; }

    // Single synchronous attempt (used by non-pipelined backends, self-test, and hop-test).
    AttemptResult run_attempt(uint64_t nonce, const U256 &bound);

    // 2-slot pipelined launch/collect (for sm_120a max throughput).
    PendingAttempt launch_pipelined(uint64_t nonce, const U256 &bound);
    AttemptResult collect_pipelined(const PendingAttempt &pending);
    void drain_stream();

    // Build PlainProof for a winning tile (row, col) of the given attempt.
    PlainProof build_proof(const AttemptResult &attempt, uint32_t tile_row, uint32_t tile_col);

    // Run GPU-vs-CPU parity verification across a small matrix (works for any backend and K=2048/4096).
    static bool run_gpu_parity_test(int device_id, int force_backend, std::string &report, int test_k = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    GpuInfo info_;
    GpuProfile prof_;
    PearlConfig config_;
    bool blocking_sync_ = true;
    size_t l2_persist_bytes_ = 0;
    bool double_buffered_a_ = false;
    double ema_attempt_us_ = 0.0;
    bool has_job_ = false;
    uint64_t current_job_seq_ = 0;
    std::array<uint8_t, 32> job_key_{};
    std::array<uint8_t, 32> b_seed_{};
    std::array<uint8_t, 8> cur_nonce_bytes_{};

    MerkleTree tree_a_;
    MerkleTree tree_b_;

    std::array<uint8_t, 32> set_tree_nonce(const std::array<uint8_t, 8> &nb);
    bool build_zero_tree_gpu(const std::array<uint8_t, 32> &key, int count,
                             bool is_b_tree, int max_download_nodes);
    void generate_noised_gpu(const std::array<uint8_t, 32> &seed,
                             const std::array<uint8_t, 32> &label,
                             int rows, bool is_a, void *stream_ptr);
};

} // namespace pearl
