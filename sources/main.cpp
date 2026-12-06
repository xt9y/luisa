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

#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <cmath>
#include <cstdio>
#include <exception>

using namespace luisa;
using namespace luisa::compute;

struct Vertex
{
    float4 position;
    float4 normal;
};

struct Varying
{
    float4 position;
    float4 color;
};

LUISA_STRUCT(Vertex, position, normal) {};
LUISA_STRUCT(Varying, position, color) {};

int main(int argc, char **argv)
{
    try
    {
        Context context{argv[0]};
        auto gpu = device::create_device(context);
        auto stream = gpu.create_stream(StreamTag::GRAPHICS);

        ImGuiWindow::Config config;
        config.size = make_uint2(1280u, 720u);
        config.dpi_aware = false;
        config.docking = false;
        config.multi_viewport = false;
        config.vsync = true;
        ImGuiWindow window{gpu, stream, "Luisa", config};

        // One cube mesh, with separate face normals.
        const float3 corners[] = {
            {-.5f,-.5f,-.5f}, { .5f,-.5f,-.5f},
            { .5f, .5f,-.5f}, {-.5f, .5f,-.5f},
            {-.5f,-.5f, .5f}, { .5f,-.5f, .5f},
            { .5f, .5f, .5f}, {-.5f, .5f, .5f}
        };
        const uint faces[6][4] = {
            {0,3,2,1}, {4,5,6,7}, {0,4,7,3},
            {1,2,6,5}, {0,1,5,4}, {3,7,6,2}
        };
        const float3 normals[] = {
            {0,0,-1}, {0,0,1}, {-1,0,0},
            {1,0,0}, {0,-1,0}, {0,1,0}
        };
        Vertex vertices[24];
        uint indices[36];
        for (uint f = 0; f < 6; ++f)
        {
            for (uint v = 0; v < 4; ++v)
                vertices[f * 4 + v] = {
                    make_float4(corners[faces[f][v]], 1.f),
                    make_float4(normals[f], 0.f)
                };
            const uint b = f * 4;
            const uint i = f * 6;
            indices[i+0] = b;     indices[i+1] = b+1;
            indices[i+2] = b+2;   indices[i+3] = b;
            indices[i+4] = b+2;   indices[i+5] = b+3;
        }
        auto vb = gpu.create_buffer<Vertex>(24);
        auto ib = gpu.create_buffer<uint>(36);
        stream << vb.copy_from(luisa::span{vertices, 24u})
               << ib.copy_from(luisa::span{indices, 36u})
               << synchronize();

        MeshFormat format;
        const VertexAttribute attributes[] = {
            {VertexAttributeType::Position, PixelFormat::RGBA32F},
            {VertexAttributeType::Normal, PixelFormat::RGBA32F}
        };
        format.emplace_vertex_stream(attributes);
        VertexBufferView vertex_view{vb};

        // The instance ID selects a grid cell; all instances share vb and ib.
        RasterStageKernel vert = [](Var<AppData> v, UInt side, Float scale, Float aspect) noexcept
        {
            Float x = (v.instance_id % side).cast<float>();
            Float z = (v.instance_id / side).cast<float>();
            Float center = (side.cast<float>() - 1.f) * .5f;
            Float3 p = v.position + make_float3((x-center)*1.25f, 0.f, (z-center)*1.25f);
            Float px = dot(p, make_float3(.7071068f, 0.f, -.7071068f));
            Float py = dot(p, make_float3(-.4082483f, .8164966f, -.4082483f));
            Float pz = dot(p, make_float3(.5773503f));
            Var<Varying> o;
            o.position = make_float4(px * scale / aspect, -py * scale,
                                     .5f - pz * scale * .25f, 1.f);
            Float light = .28f + .72f * max(dot(v.normal, make_float3(.2672612f,.8017837f,.5345225f)), 0.f);
            o.color = make_float4(make_float3(.32f,.68f,.92f) * light, 1.f);
            return o;
        };
        RasterStageKernel frag = [](Var<Varying> v) noexcept { return v.color; };
        RasterKernel<decltype(vert), decltype(frag)> kernel{vert, frag};

        // The pinned Vulkan backend supports serialized raster shaders only.
        gpu.compile_to(kernel, format, "luisa-voxel.raster");
        auto shader = gpu.load_raster_shader<uint, float, float>("luisa-voxel.raster");
        auto clear = gpu.compile<2>([](ImageFloat image) noexcept {
            image.write(dispatch_id().xy(), make_float4(.045f,.055f,.07f,1.f));
        });
        auto present = gpu.compile<2>([](ImageFloat src, ImageFloat dst) noexcept {
            auto p = dispatch_id().xy();
            dst.write(p, src.read(p));
        });

        RasterState state{};
        state.cull_mode = CullMode::None;
        state.depth_state = DepthState{
            .enable_depth = true, .comparison = Comparison::Less, .write = true
        };

        // ImGui uses compute rasterization on Vulkan; its framebuffer is not
        // necessarily a hardware render target. Keep the scene target separate.
        Image<float> target;
        DepthBuffer depth;
        int instances = 1;
        while (!window.should_close())
        {
            window.prepare_frame();
            if (window.should_close())
            {
                window.render_frame();
                break;
            }
            auto &framebuffer = window.framebuffer();
            if (framebuffer)
            {
                auto size = framebuffer.size();
                if (size.x && size.y)
                {
                    if (!target || any(target.size() != size))
                    {
                        stream << synchronize();
                        target = gpu.create_image<float>(PixelStorage::BYTE4, size, 1u, false, true);
                        depth = gpu.create_depth_buffer(DepthFormat::D32, size);
                    }

                    ImGui::Begin("Voxel");
                    ImGui::SliderInt("Instances", &instances, 1, 64);
                    ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
                    ImGui::End();

                    uint side = static_cast<uint>(std::ceil(std::sqrt(static_cast<float>(instances))));
                    float scale = .85f / static_cast<float>(side);
                    float aspect = static_cast<float>(size.x) / static_cast<float>(size.y);
                    if (aspect < 1.f) scale *= aspect;
                    luisa::vector<RasterMesh> meshes;
                    meshes.emplace_back(luisa::span<VertexBufferView const>{&vertex_view, 1u},
                                        ib, static_cast<uint>(instances), 0u);

                    stream << clear(target).dispatch(size)
                           << depth.clear(1.f)
                           << shader(side, scale, aspect).draw(std::move(meshes), format,
                                  Viewport{0u, 0u, size.x, size.y}, state, &depth, target)
                           << present(target, framebuffer).dispatch(size);
                }
            }
            window.render_frame();
        }
        stream << synchronize();
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
