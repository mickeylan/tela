#include "core/capacity.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/os/nvml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::cuda {
namespace {

using namespace admission;

int resolve_dev(int device, int fallback = -1) noexcept {
  if (device >= 0) return device;
  if (!os::has_cuda_driver()) return fallback;
  int dev = fallback;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return fallback;
  }
  return dev;
}

int dev_attr(int dev, cudaDeviceAttr attr) noexcept {
  int val = 0;
  if (dev < 0 || cudaDeviceGetAttribute(&val, attr, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return val;
}

void format_device_uuid(const cudaUUID_t& uuid, char (&out)[64]) noexcept {
  const auto* b = reinterpret_cast<const unsigned char*>(uuid.bytes);
  std::snprintf(out, sizeof(out),
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

os::NvmlDevice lookup_nvml(const os::NvmlClient& nvml, int device) {
  if (!nvml.is_ready() || device < 0) return nullptr;
  char pci[64]{};
  const bool has_pci = cudaDeviceGetPCIBusId(pci, static_cast<int>(sizeof(pci)), device) == cudaSuccess;
  if (!has_pci) (void)cudaGetLastError();
  char uuid[64]{};
  bool has_uuid = false;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
    format_device_uuid(prop.uuid, uuid);
    has_uuid = true;
  } else {
    (void)cudaGetLastError();
  }
  return nvml.lookup_device(has_pci ? pci : nullptr, has_uuid ? uuid : nullptr, static_cast<unsigned int>(device));
}

std::optional<std::size_t> nvml_free_bytes(int device) {
  const os::NvmlClient& nvml = os::NvmlClient::instance();
  if (!nvml.has_memory_info()) return {};
  const os::NvmlDevice h = lookup_nvml(nvml, device);
  if (!h) return {};
  os::NvmlMemory info{};
  const os::NvmlReturn rc = nvml.memory_info(h, &info);
  if (!nvml_available_status(rc)) {
    nvml.note_unavailable(rc);
    return {};
  }
  if (!info.total || info.free > info.total) throw std::runtime_error("invalid NVML memory reading");
  return checked::narrow<std::size_t>(info.free);
}

std::size_t query_graph_pool_reserved_bytes(int device) noexcept {
  std::size_t bytes = 0;
  if (cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrReservedMemCurrent, &bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return bytes;
}

std::size_t query_default_mempool_reserved_bytes(int device) noexcept {
  cudaMemPool_t pool = nullptr;
  if (cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess || pool == nullptr) {
    (void)cudaGetLastError();
    return 0;
  }
  std::size_t bytes = 0;
  if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return bytes;
}

DeviceVramInfo query_vram_locked(int device) {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (device < 0 || device >= count)
    throw std::invalid_argument("invalid CUDA device ordinal " + std::to_string(device));
  gpu::DeviceGuard guard(device);
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  if (!total_b || free_b > total_b) throw std::runtime_error("invalid CUDA memory reading");
  return {free_b, total_b};
}

struct DeviceSample {
  Reading reading{};
  std::size_t total_bytes = 0;
};

DeviceSample sample_device_detail(int device, std::size_t owned_bytes, bool is_uma) {
  const DeviceVramInfo info = query_vram_locked(device);
  const auto nvml_free = nvml_free_bytes(device);
  const std::size_t reported_free = nvml_free ? std::min(info.free_bytes, *nvml_free) : info.free_bytes;
  const std::size_t host_total = is_uma ? os::host_mem_info().total_bytes : 0;
  return {
      .reading = observe_device_reading(DeviceObservationInput{
          .reported_free_bytes = reported_free,
          .total_bytes = info.total_bytes,
          .owned_bytes = owned_bytes,
          .nvml_process_usage_bytes = process_usage_bytes(device),
          .graph_pool_reserved_bytes = query_graph_pool_reserved_bytes(device),
          .default_mempool_reserved_bytes = query_default_mempool_reserved_bytes(device),
          .is_unified_memory = is_uma,
          .host_total_ram_bytes = host_total,
      }),
      .total_bytes = info.total_bytes,
  };
}

std::vector<Limit> discover_resource(Resource r) {
  if (r.kind != ResourceKind::device && r.kind != ResourceKind::process)
    throw std::invalid_argument("missing memory resource");
  int integrated = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, r.id));
  const bool is_uma = integrated != 0;
  const Reading dev = sample_device_detail(r.id, 0, is_uma).reading;
  return {{{ResourceKind::device, r.id},
           Account{.free_bytes = dev.free_bytes, .cap_bytes = dev.cap_bytes, .observed_used_bytes = dev.used_bytes},
           true,
           is_uma},
          {{ResourceKind::process, r.id},
           Account{.free_bytes = dev.free_bytes, .observed_used_bytes = dev.used_bytes},
           true,
           false}};
}

std::optional<DeviceSample> refresh_device_pair(Ledger& ledger, int device) {
  const Resource target{ResourceKind::device, device}, proc{ResourceKind::process, device};
  if (ledger.ensure(target)) return std::nullopt;
  std::optional<DeviceSample> sample;
  ledger.refresh(
      [&](const Limit& lim) -> std::optional<Reading> {
        if (!sample) {
          const bool is_uma = lim.resource.kind == ResourceKind::device ? lim.is_unified_memory
                                                                        : is_unified_memory(lim.resource.id);
          sample = sample_device_detail(lim.resource.id, lim.account.owned_bytes, is_uma);
        }
        if (lim.resource.kind == ResourceKind::device) return sample->reading;
        if (lim.resource.kind == ResourceKind::process) {
          return observe_process_reading(sample->reading.free_bytes, sample->reading.used_bytes);
        }
        return observe_host_memory(lim);
      },
      false, std::array{target, proc});
  return sample;
}

struct DeviceDiscoverRegistrar {
  DeviceDiscoverRegistrar() noexcept { register_device_discover(discover_resource); }
} const g_device_discover_registrar;

std::size_t available_vram_bytes(int device, std::size_t cap_bytes, std::size_t owned_bytes,
                                 std::size_t fixed_bytes = 0) {
  if (!os::has_cuda_driver()) throw std::runtime_error("no CUDA driver");
  if (device < 0) CUDA_CHECK(cudaGetDevice(&device));
  register_device_discover(discover_resource);
  auto& ledger = memory_ledger();
  const Resource target{ResourceKind::device, device}, proc{ResourceKind::process, device};
  const std::optional<DeviceSample> sample = refresh_device_pair(ledger, device);
  const Account dev_acc = ledger.inspect(target)->account, proc_acc = ledger.inspect(proc)->account;
  return usable_device_vram_bytes(DeviceUsableInput{
      .device_account = dev_acc,
      .process_account = proc_acc,
      .total_bytes = sample ? sample->total_bytes : dev_acc.cap_bytes.value_or(0),
      .owned_bytes = owned_bytes,
      .cap_bytes = cap_bytes,
      .fixed_bytes = fixed_bytes,
      .is_wddm = is_wddm_device(device),
  });
}

}  // namespace

DeviceVramInfo device_vram_info(int device) {
  if (!os::has_cuda_driver()) throw std::runtime_error("no CUDA driver");
  if (device == -1) CUDA_CHECK(cudaGetDevice(&device));
  return query_vram_locked(device);
}

std::optional<DeviceVramInfo> try_device_vram_info(int device) noexcept {
  if (!os::has_cuda_driver()) return {};
  try {
    return device_vram_info(device);
  } catch (...) {
    (void)cudaGetLastError();
    return {};
  }
}

std::optional<std::size_t> process_usage_bytes(int device) {
  const os::NvmlClient& nvml = os::NvmlClient::instance();
  if (!nvml.has_compute_running_processes() && !nvml.has_graphics_running_processes()) return {};
  const os::NvmlDevice h = lookup_nvml(nvml, device);
  return h ? nvml.process_usage_bytes(h, os::process_id()) : std::nullopt;
}

std::size_t self_used_bytes(int device) noexcept {
  if (!os::has_cuda_driver()) return 0;
  const int dev = resolve_dev(device, -1);
  if (dev < 0) return 0;
  const auto info = try_device_vram_info(dev);
  try {
    if (const auto u = process_usage_bytes(dev); u && *u > 0 && (!info || *u <= info->total_bytes)) return *u;
  } catch (...) {}
  return info ? vram::sat_sub(info->total_bytes, info->free_bytes) : 0;
}

bool is_unified_memory(int device) noexcept {
  return os::has_cuda_driver() && dev_attr(resolve_dev(device, 0), cudaDevAttrIntegrated) != 0;
}

bool is_wddm_device(int device) noexcept {
  if (!os::has_cuda_driver()) return false;
  const int dev = resolve_dev(device, 0);
  if (dev < 0) return false;
  const bool integrated = dev_attr(dev, cudaDevAttrIntegrated) != 0;
  const int tcc = os::k_is_windows ? dev_attr(dev, cudaDevAttrTccDriver) : 0;
  return os::resolve_is_wddm(os::k_is_windows, os::is_wsl(), integrated, tcc);
}

os::HostBudget probe_host_budget(int device) noexcept {
  os::HostCapacity cap{};
  try {
    cap = refresh_host_capacity();
  } catch (...) {
    cap = os::host_capacity();
  }
  std::optional<std::size_t> dxgi;
  if (os::k_is_windows && os::has_cuda_driver()) {
    const int dev = resolve_dev(device, 0);
    cudaDeviceProp prop{};
    if (dev >= 0 && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.luidDeviceNodeMask != 0) {
      std::array<char, 8> luid{};
      std::memcpy(luid.data(), prop.luid, luid.size());
      dxgi = os::windows_dxgi_non_local_budget_bytes(luid, prop.luidDeviceNodeMask);
    } else if (dev >= 0) {
      (void)cudaGetLastError();
    }
  }
  return build_live_host_budget(cap, &memory_ledger(), os::currently_pinned_bytes(), os::process_private_rss_bytes(),
                                !is_unified_memory(device), dxgi, os::k_is_windows);
}

std::optional<Reading> observe_memory(const Limit& lim) {
  if (lim.resource.kind == ResourceKind::device) {
    return sample_device_detail(lim.resource.id, lim.account.owned_bytes, lim.is_unified_memory).reading;
  }
  if (lim.resource.kind == ResourceKind::process) {
    const Reading dev =
        sample_device_detail(lim.resource.id, lim.account.owned_bytes, is_unified_memory(lim.resource.id)).reading;
    return observe_process_reading(dev.free_bytes, dev.used_bytes);
  }
  return observe_host_memory(lim);
}

Ledger::Grant reserve_device_vram(int device, std::size_t bytes) {
  register_device_discover(discover_resource);
  auto& ledger = memory_ledger();
  (void)refresh_device_pair(ledger, device);
  const std::array req{Amount{{ResourceKind::device, device}, bytes}};
  return ledger.reserve(req);
}

}  // namespace tela::cuda

namespace tela::vram {

std::size_t headroom_bytes(int device) noexcept {
  if (!os::has_cuda_driver()) return k_min_safety_bytes;
  const int dev = cuda::resolve_dev(device, 0);
  if (dev < 0) return k_min_safety_bytes;
  const auto info = cuda::try_device_vram_info(dev);
  if (!info.has_value()) return k_min_safety_bytes;
  return steady_floor_bytes(cuda::is_wddm_device(dev), info->total_bytes);
}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes) {
  if (!os::has_cuda_driver()) throw std::runtime_error("vram::usable_bytes: no CUDA driver");
  return cuda::available_vram_bytes(device, cap_bytes, owned_bytes, fixed_bytes);
}

}  // namespace tela::vram
