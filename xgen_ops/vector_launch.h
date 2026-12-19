#pragma once

#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include <c10/core/DeviceGuard.h>
#include <c10/util/Exception.h>
#include <algorithm>
#include <cstdint>
#include <string_view>

namespace h3_fusion {

constexpr bool is_a2(std::string_view soc) {
    return soc == "Ascend910B1" || soc == "Ascend910B2" || soc == "Ascend910B2C" ||
           soc == "Ascend910B3" || soc == "Ascend910B4" || soc == "Ascend910B4-1";
}

constexpr bool compatible(std::string_view compiled, const char* actual) {
    if (!actual) return false;
    if (is_a2(compiled)) return is_a2(actual);
    constexpr std::string_view prefix = "Ascend910_93";
    return compiled.size() == prefix.size() + 2 && compiled.substr(0, prefix.size()) == prefix &&
           compiled[prefix.size()] >= '0' && compiled[prefix.size()] <= '9' &&
           compiled.back() >= '0' && compiled.back() <= '9' && compiled == actual;
}

static inline uint32_t query_vector_cores() {
    const char* actual = aclrtGetSocName();
    TORCH_CHECK(compatible(H3_FUSION_SOC, actual), "H3 fusion built for ", H3_FUSION_SOC,
                ", runtime SoC ", actual ? actual : "unknown");
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform, "Cannot query Ascend platform");
    uint64_t ub = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    // GetCoreMemSize reports usable bytes (196352 on CANN 9.1 / B3),
    // not the 192 KiB physical size in the platform INI. The largest
    // cached NQ2 tile uses 34 * 5696 + 1600 bytes, see f2bc_cached_kernel.
    constexpr uint64_t required_ub = 34 * 5696 + 1600;
    TORCH_CHECK(ub >= required_ub, "Insufficient H3 fusion UB: ", ub, " bytes");
    const auto cores = platform->GetCoreNumAiv();
    TORCH_CHECK(cores > 0, "No AIV cores available for H3 fusion");
    return cores;
}

// The SKU and physical platform resources are constant for a visible device.
// Keep one successful lookup per library and submitting thread. Switching the
// guarded input device invalidates it. Never cache the shape or launch limit.
static inline uint32_t vector_blocks(const c10::DeviceGuard& guard, int64_t limit, uint64_t tasks) {
    struct Resources { int device; uint32_t cores; };
    static thread_local Resources cached{-1, 0};
    const int device = guard.current_device().index();
    if (!cached.cores || cached.device != device) {
        cached = {device, query_vector_cores()};
    }
    TORCH_CHECK(limit > 0 && tasks > 0, "No work for H3 fusion");
    return std::min<uint64_t>(tasks, std::min<uint64_t>(cached.cores, limit));
}

}  // namespace h3_fusion
