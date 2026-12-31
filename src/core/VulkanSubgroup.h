#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "core/Env.h"

namespace spirula {

struct SubgroupSizeOverride {
    bool present = false;
    bool valid = false;
    uint32_t width = 0;
};

// Return 32 when it is supported; zero leaves the runtime's previous default
// unchanged. This avoids inventing a new width on other devices.
inline uint32_t defaultSubgroupSize(uint32_t min, uint32_t max) {
    if (!min || !max) return 0;
    return min <= 32 && max >= 32 ? 32 : 0;
}

// SS_VK_SUBGROUP is a power-of-two subgroup width. Invalid values are reported
// by the caller rather than silently clamped to a different width.
inline SubgroupSizeOverride readSubgroupSizeOverride() {
    SubgroupSizeOverride out;
    const char* text = env("VK_SUBGROUP");
    if (!text || !text[0]) return out;
    out.present = true;
    errno = 0;
    char* end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value == 0 ||
        (value & (value - 1)) ||
        value > std::numeric_limits<uint32_t>::max())
        return out;
    out.valid = true;
    out.width = static_cast<uint32_t>(value);
    return out;
}

}  // namespace spirula
