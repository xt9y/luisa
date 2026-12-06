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

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

using namespace luisa;
using namespace luisa::compute;

struct Vertex
{
    float4 position;
    float4 normal;
};

LUISA_STRUCT(Vertex, position, normal) {};

int main(int, char **argv)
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

        // Strict XIR Vulkan builds omit the legacy DSL raster extension.
        // NativeShaderExt compiles GLSL with the bundled glslang instead.
        auto *native = gpu.extension<NativeShaderExt>();
        if (!native) throw std::runtime_error("Native shader extension unavailable");

        NativeRasterShaderCompileInfo info;
        info.vertex.language = NativeShaderLanguage::GLSL;
        info.vertex.entry_point = "main";
        info.vertex.push_constant_size = 12u;
        info.vertex.source = R"(
#version 450
layout(location = 0) in vec4 position;
layout(location = 1) in vec4 normal;
layout(location = 0) flat out vec4 color;
layout(push_constant) uniform Push {
    uint side;
    float scale;
    float aspect;
} u;
void main()
{
    uint id = uint(gl_InstanceIndex);
    vec2 cell = vec2(float(id % u.side), float(id / u.side));
    vec2 offset = (cell + 0.5) * (2.0 / float(u.side)) - 1.0;
    vec3 p = position.xyz;
    float x = dot(p, vec3(0.7071068, 0.0, -0.7071068));
    float y = dot(p, vec3(-0.4082483, 0.8164966, -0.4082483));
    gl_Position = vec4(offset + vec2(x / u.aspect, -y) * u.scale, 0.5, 1.0);
    float light = 0.28 + 0.72 * max(dot(normal.xyz, vec3(0.2672612, 0.8017837, 0.5345225)), 0.0);
    // Fixed orthographic view: exactly the three positive-axis faces are visible.
    color = vec4(vec3(0.32, 0.68, 0.92) * light, dot(normal.xyz, vec3(1.0)));
}
)";
        info.pixel.language = NativeShaderLanguage::GLSL;
        info.pixel.entry_point = "main";
        info.pixel.push_constant_size = 12u;
        info.pixel.source = R"(
#version 450
layout(location = 0) flat in vec4 color;
layout(location = 0) out vec4 result;
void main()
{
    if (color.a < 0.0) discard;
    result = vec4(color.rgb, 1.0);
}
)";
        auto shader = native->create_raster_shader(info);
        if (!shader) throw std::runtime_error("Voxel raster shader creation failed");
        auto clear = gpu.compile<2>([](ImageFloat image) noexcept {
            image.write(dispatch_id().xy(), make_float4(.045f,.055f,.07f,1.f));
        });
        auto present = gpu.compile<2>([](ImageFloat src, ImageFloat dst) noexcept {
            auto p = dispatch_id().xy();
            dst.write(p, src.read(p));
        });

        RasterState state{};
        state.cull_mode = CullMode::None;
        // No depth attachment in strict Vulkan: the fixed-view cubes occupy
        // separate screen cells and the shader rejects their hidden faces.

        // ImGui uses compute rasterization on Vulkan; its framebuffer is not
        // necessarily a hardware render target. Keep the scene target separate.
        Image<float> target;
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
                                        ib.view(), static_cast<uint>(instances), 0u);

                    auto launcher = shader.launcher();
                    launcher.add_uniform(side).add_uniform(scale).add_uniform(aspect);
                    stream << clear(target).dispatch(size)
                           << std::move(launcher).draw(std::move(meshes), format,
                                  Viewport{0u, 0u, size.x, size.y}, state, nullptr, target)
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
