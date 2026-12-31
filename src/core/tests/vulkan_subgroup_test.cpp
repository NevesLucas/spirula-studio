#include "core/VulkanSubgroup.h"

#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#define setenv(name, value, overwrite) _putenv_s(name, value)
#define unsetenv(name) _putenv_s(name, "")
#endif

namespace {

int failures = 0;

void check(bool condition, const char* label) {
    if (!condition) {
        std::printf("FAIL %s\n", label);
        ++failures;
    }
}

void expect(const char* value, bool present, bool valid, uint32_t width) {
    if (value) setenv("SS_VK_SUBGROUP", value, 1);
    else unsetenv("SS_VK_SUBGROUP");
    unsetenv("SSPLAT_VK_SUBGROUP");
    const auto parsed = spirula::readSubgroupSizeOverride();
    check(parsed.present == present && parsed.valid == valid && parsed.width == width,
          value ? value : "unset");
}

}  // namespace

int main() {
    check(spirula::defaultSubgroupSize(32, 64) == 32, "default prefers 32");
    check(spirula::defaultSubgroupSize(64, 64) == 0, "default preserves wave64 fallback");
    check(spirula::defaultSubgroupSize(8, 16) == 0, "default preserves narrow fallback");
    check(spirula::defaultSubgroupSize(48, 64) == 0, "default skips unsupported 32");
    check(spirula::defaultSubgroupSize(24, 48) == 32, "default prefers 32 in a wide range");
    check(spirula::defaultSubgroupSize(40, 48) == 0, "default avoids invalid widths");
    check(spirula::defaultSubgroupSize(0, 0) == 0, "default without control is unpinned");
    expect(nullptr, false, false, 0);
    expect("32", true, true, 32);
    expect("64", true, true, 64);
    expect("3", true, false, 0);
    expect("0", true, false, 0);
    expect("32x", true, false, 0);
    expect("999999999999999999999999", true, false, 0);
    unsetenv("SS_VK_SUBGROUP");
    unsetenv("SSPLAT_VK_SUBGROUP");
    std::printf(failures ? "vulkan_subgroup_test: FAILED\n" : "vulkan_subgroup_test: PASSED\n");
    return failures ? 1 : 0;
}
