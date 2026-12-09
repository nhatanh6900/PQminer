#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pearl {

struct GpuTelemetry {
    bool valid = false;
    int temp_c = 0;
    int fan_pct = 0;
    double power_w = 0.0;
    int pclk_mhz = 0;
    int mclk_mhz = 0;
};

// Dedicated background NVML sensor cache thread (NEVER called on the GPU mining hot path!).
class NvmlMonitor {
public:
    explicit NvmlMonitor(std::vector<std::string> pci_bus_ids);
    ~NvmlMonitor();

    NvmlMonitor(const NvmlMonitor &) = delete;
    NvmlMonitor &operator=(const NvmlMonitor &) = delete;

    void start();
    void stop();

    // Wait-free/fast cached read for /summary and periodic status reporter.
    GpuTelemetry get(size_t worker_idx) const;
    bool available() const { return available_.load(std::memory_order_acquire); }

private:
    void poll_loop();

    std::vector<std::string> pci_bus_ids_;
    mutable std::mutex mtx_;
    std::vector<GpuTelemetry> cache_;
    std::atomic<bool> available_{false};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

} // namespace pearl
