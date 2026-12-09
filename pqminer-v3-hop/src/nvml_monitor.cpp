#include "nvml_monitor.h"

#include <chrono>
#include <dlfcn.h>

namespace pearl {

namespace {

using nvmlReturn_t = int;
using nvmlDevice_t = void *;
constexpr nvmlReturn_t NVML_SUCCESS = 0;
constexpr unsigned int NVML_TEMPERATURE_GPU = 0;
constexpr unsigned int NVML_CLOCK_GRAPHICS = 0;
constexpr unsigned int NVML_CLOCK_MEM = 2;

using FnInitV2 = nvmlReturn_t (*)();
using FnShutdown = nvmlReturn_t (*)();
using FnGetHandleByPci = nvmlReturn_t (*)(const char *, nvmlDevice_t *);
using FnGetHandleByIdx = nvmlReturn_t (*)(unsigned int, nvmlDevice_t *);
using FnGetTemp = nvmlReturn_t (*)(nvmlDevice_t, unsigned int, unsigned int *);
using FnGetPower = nvmlReturn_t (*)(nvmlDevice_t, unsigned int *);
using FnGetFan = nvmlReturn_t (*)(nvmlDevice_t, unsigned int *);
using FnGetClock = nvmlReturn_t (*)(nvmlDevice_t, unsigned int, unsigned int *);

} // namespace

NvmlMonitor::NvmlMonitor(std::vector<std::string> pci_bus_ids)
    : pci_bus_ids_(std::move(pci_bus_ids)), cache_(pci_bus_ids_.size()) {}

NvmlMonitor::~NvmlMonitor() { stop(); }

void NvmlMonitor::start() {
    if (thread_.joinable() || pci_bus_ids_.empty()) return;
    stop_.store(false);
    thread_ = std::thread(&NvmlMonitor::poll_loop, this);
}

void NvmlMonitor::stop() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
}

GpuTelemetry NvmlMonitor::get(size_t worker_idx) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (worker_idx >= cache_.size()) return {};
    return cache_[worker_idx];
}

void NvmlMonitor::poll_loop() {
    void *lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("/usr/lib/wsl/lib/libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return;

    auto p_init = reinterpret_cast<FnInitV2>(dlsym(lib, "nvmlInit_v2"));
    if (!p_init) p_init = reinterpret_cast<FnInitV2>(dlsym(lib, "nvmlInit"));
    auto p_shut = reinterpret_cast<FnShutdown>(dlsym(lib, "nvmlShutdown"));
    auto p_by_pci = reinterpret_cast<FnGetHandleByPci>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    if (!p_by_pci) p_by_pci = reinterpret_cast<FnGetHandleByPci>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId"));
    auto p_by_idx = reinterpret_cast<FnGetHandleByIdx>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    if (!p_by_idx) p_by_idx = reinterpret_cast<FnGetHandleByIdx>(dlsym(lib, "nvmlDeviceGetHandleByIndex"));
    auto p_temp = reinterpret_cast<FnGetTemp>(dlsym(lib, "nvmlDeviceGetTemperature"));
    auto p_pwr  = reinterpret_cast<FnGetPower>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
    auto p_fan  = reinterpret_cast<FnGetFan>(dlsym(lib, "nvmlDeviceGetFanSpeed"));
    auto p_clk  = reinterpret_cast<FnGetClock>(dlsym(lib, "nvmlDeviceGetClockInfo"));

    if (!p_init || !p_shut || p_init() != NVML_SUCCESS) {
        dlclose(lib);
        return;
    }

    std::vector<nvmlDevice_t> handles(pci_bus_ids_.size(), nullptr);
    bool any_handle = false;
    for (size_t i = 0; i < pci_bus_ids_.size(); i++) {
        nvmlDevice_t h = nullptr;
        if (p_by_pci && !pci_bus_ids_[i].empty() && p_by_pci(pci_bus_ids_[i].c_str(), &h) == NVML_SUCCESS) {
            handles[i] = h;
            any_handle = true;
        } else if (p_by_idx && p_by_idx(static_cast<unsigned int>(i), &h) == NVML_SUCCESS) {
            handles[i] = h;
            any_handle = true;
        }
    }

    if (!any_handle) {
        p_shut();
        dlclose(lib);
        return;
    }
    available_.store(true, std::memory_order_release);

    while (!stop_.load()) {
        std::vector<GpuTelemetry> snap(handles.size());
        for (size_t i = 0; i < handles.size(); i++) {
            if (!handles[i]) continue;
            GpuTelemetry t{};
            unsigned int v = 0;
            if (p_temp && p_temp(handles[i], NVML_TEMPERATURE_GPU, &v) == NVML_SUCCESS) {
                t.temp_c = static_cast<int>(v);
                t.valid = true;
            }
            if (p_pwr && p_pwr(handles[i], &v) == NVML_SUCCESS) {
                t.power_w = static_cast<double>(v) / 1000.0;
                t.valid = true;
            }
            if (p_fan && p_fan(handles[i], &v) == NVML_SUCCESS) {
                t.fan_pct = static_cast<int>(v);
            }
            if (p_clk && p_clk(handles[i], NVML_CLOCK_GRAPHICS, &v) == NVML_SUCCESS) {
                t.pclk_mhz = static_cast<int>(v);
            }
            if (p_clk && p_clk(handles[i], NVML_CLOCK_MEM, &v) == NVML_SUCCESS) {
                t.mclk_mhz = static_cast<int>(v);
            }
            snap[i] = t;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cache_.swap(snap);
        }
        for (int s = 0; s < 20 && !stop_.load(); s++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    p_shut();
    dlclose(lib);
}

} // namespace pearl
