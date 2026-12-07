#pragma once
#include <luisa/luisa-compute.h>
#ifdef __APPLE__
#include <luisa/backends/ext/vk_config_ext.h>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#endif

namespace device
{
#ifdef __APPLE__
    class MoltenVKConfig final : public luisa::compute::VulkanDeviceConfigExt
    {
        std::filesystem::path library;

    public:

        explicit MoltenVKConfig(std::filesystem::path path)
            : library(std::move(path))
        {
        }

        VulkanLibPath external_vulkan_lib_path() noexcept override
        {
            if (library.empty()) return {};

            return {
                library.parent_path(),
                library.filename().string()
            };
        }

        // ImGui uses bindless textures, but needs only a small heap.
        uint32_t requested_bindless_heap_capacity() const noexcept override
        {
            return 4096u;
        }

        // MoltenVK currently rejects Luisa's SPV_KHR_expect_assume output
        // after translating it to SPV_EXPECT(...) in Metal source.
        bool enable_shader_expect_assume() const noexcept override
        {
            return false;
        }
    };

    inline std::filesystem::path moltenvk_library()
    {
        namespace fs = std::filesystem;

        if (const char *override_path = std::getenv("LUISA_VULKAN_LIBRARY"))
        {
            if (*override_path)
            {
                const fs::path path = fs::absolute(override_path);

                if (!fs::is_regular_file(path))
                    throw std::runtime_error(
                        "LUISA_VULKAN_LIBRARY does not name a library file"
                    );

                return path;
            }
        }

        std::vector<fs::path> candidates;

        if (const char *sdk = std::getenv("VULKAN_SDK"))
        {
            const fs::path path(sdk);
            candidates.push_back(path / "lib/libMoltenVK.dylib");
            candidates.push_back(path / "macOS/lib/libMoltenVK.dylib");
        }

        if (const char *prefix = std::getenv("HOMEBREW_PREFIX"))
        {
            const fs::path path(prefix);
            candidates.push_back(path / "opt/molten-vk/lib/libMoltenVK.dylib");
            candidates.push_back(path / "lib/libMoltenVK.dylib");
        }

        candidates.emplace_back("/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib");
        candidates.emplace_back("/opt/homebrew/lib/libMoltenVK.dylib");
        candidates.emplace_back("/usr/local/opt/molten-vk/lib/libMoltenVK.dylib");
        candidates.emplace_back("/usr/local/lib/libMoltenVK.dylib");

        for (const auto &path : candidates)
        {
            std::error_code error;

            if (fs::is_regular_file(path, error))
                return fs::absolute(path);
        }

        // The default Volk search also supports Vulkan loader and frameworks.
        return {};
    }
#endif

    inline luisa::compute::Device create_device(luisa::compute::Context &context)
    {
#ifdef __APPLE__
        luisa::compute::DeviceConfig config;
        config.extension = luisa::make_unique<MoltenVKConfig>(moltenvk_library());

        return context.create_device("vk", &config);
#else
        return context.create_device("vk");
#endif
    }
}

