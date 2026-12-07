#include "sources/init.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <cstdio>
#include <exception>
#include <cstdint>
#include <utility>

// Compile the single-header dependencies in this translation unit only.
#define CGLTF_IMPLEMENTATION
#define CLUSTERLOD_IMPLEMENTATION
#include "sources/geom.h"
#undef CLUSTERLOD_IMPLEMENTATION
#undef CGLTF_IMPLEMENTATION

namespace lcompute = luisa::compute;
using luisa::uint;

typedef struct Shader {
    const char* name = nullptr;
    luisa::compute::Image<float> viewport_image;
    uint64_t viewport_texture;
    luisa::compute::Shader2D<luisa::compute::Image<float>> viewport_shader;

    auto dispatch()
    {
        return viewport_shader(viewport_image).dispatch(viewport_image.size());
    }

    auto unregister(luisa::compute::ImGuiWindow *&W)
    {
        if (viewport_texture != 0) W->unregister_texture(viewport_texture);
    }

} Shader;

namespace init
{
    luisa::compute::Context *CONTEXT;
    luisa::compute::Device GPU;
    luisa::compute::Stream STREAM;
    luisa::compute::ImGuiWindow::Config CONFIG;
    luisa::compute::ImGuiWindow *WINDOW;

    static void luisa(char **argv)
    {
        CONTEXT = new luisa::compute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(luisa::compute::StreamTag::GRAPHICS);

    }

    static void imgui()
    {
        CONFIG.size = luisa::compute::make_uint2(1280u, 720u);
        CONFIG.vsync = true;
        CONFIG.resizable = true;
        CONFIG.dpi_aware = false;
        CONFIG.docking = false;
        CONFIG.multi_viewport = false;

        WINDOW = new luisa::compute::ImGuiWindow(
            GPU, STREAM, "Luisa", CONFIG
        );

        WINDOW->with_context([] {
            ImGui::GetIO().ConfigWindowsResizeFromEdges = true;
        });
    }

    template<typename F>
    static Shader shader(const char *name, F img_func)
    {
        luisa::compute::Image<float> image{};
        uint64_t text = 0;

        if (name != nullptr)
        {
            image = GPU.create_image<float>(
                luisa::compute::PixelStorage::BYTE4, 1280u, 720u
            );

            text = WINDOW->register_texture(
                image, luisa::compute::Sampler::linear_point_edge()
            );
        }
        else {
            image = WINDOW->framebuffer();
        }

        return Shader{
            .name = name,
            .viewport_image = std::move(image),
            .viewport_texture = text,
            .viewport_shader = GPU.compile<2>(img_func),
        };
    }
};

#define MAX_SHADER_COUNT 8
Shader SHADERS[MAX_SHADER_COUNT];

namespace renderer
{
    static void luisa(Shader shader)
    {
        init::STREAM << shader.dispatch();
    }

    static void imgui()
    {
        for (Shader shader : SHADERS) {
            if (shader.name != nullptr) {
                if (ImGui::Begin(shader.name))
                {
                    init::STREAM << shader.dispatch();
                    ImGui::Image(
                        static_cast<ImTextureID>(shader.viewport_texture),
                        ImGui::GetContentRegionAvail()
                    );
                } ImGui::End();
            }
        }

        ImGui::Begin("debug");
        ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
        ImGui::End();
    }
};

int main(int, char **argv)
{
    try
    {
        auto scene = geometry::load_scene("../sponza.glb");

        init::luisa(argv);
        init::imgui();

        geometry::Camera camera(scene);
        geometry::Residency pages(scene);
        geometry::Visibility vis(scene);

        auto render_geometry = geometry::setup(
            scene, camera, pages, vis
        );

        SHADERS[1] = init::shader("Geometry", [&](lcompute::ImageFloat image) {
            using namespace lcompute;

            UInt2 xy = dispatch_id().xy();

            UInt id = vis.id->read(
                xy.y * geometry::WIDTH + xy.x
            );

            Float4 color = make_float4(.025f, .025f, .025f, 1.f);

            if_(id != geometry::INVALID, [&] {
                UInt cluster = id / geometry::LANES;

                UInt inst = vis.cluster_info->read(cluster).y;

                color = vis.colors->read(inst);
            });

            image.write(xy, color);
        });

        SHADERS[0] = init::shader(nullptr, [](luisa::compute::ImageFloat image){
            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f)
            );
        });

        uint frame = 0;

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            camera.update();
            render_geometry();

            renderer::luisa(SHADERS[0]);
            renderer::imgui();

            init::WINDOW->render_frame();

            if (++frame % 4u == 0u)
                pages.service();
        }
        init::STREAM << luisa::compute::synchronize();

        for (Shader shader : SHADERS)
            shader.unregister(init::WINDOW);

        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
