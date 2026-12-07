#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <cstdint>
#include <memory>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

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
#define MODEL_PATH "../sponza.glb"
Shader SHADERS[MAX_SHADER_COUNT];

namespace renderer
{

    nanite_scene_info INFO{};
    nanite_config CONFIG = nanite_default_config();
    std::unique_ptr<nanite_renderer, decltype(&nanite_destroy)> *NANITE;
    model::Scene SCENE = model::load_scene(MODEL_PATH);
    Camera *CAMERA = new Camera(INFO);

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
        model::check(nanite_get_scene_info(renderer::SCENE.get(), &renderer::INFO));

        init::luisa(argv);
        init::imgui();
        
        renderer::NANITE = new nanite_renderer(
            nanite_create(renderer::SCENE.get(), &init::GPU, &init::STREAM, &renderer::CONFIG), nanite_destroy
        );

        model::check(bool(renderer::NANITE));
        renderer::SCENE.reset();

        auto buffers = nanite_get_buffers(renderer::NANITE->get());
        auto &ids = *static_cast<luisa::compute::Buffer<uint> *>(buffers.id);
        auto &cluster_info = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(buffers.cluster_info);
        auto &colors = *static_cast<luisa::compute::Buffer<luisa::float4> *>(buffers.colors);

        SHADERS[1] = init::shader("Geometry", [&](luisa::compute::ImageFloat image) 
        {
            luisa::compute::UInt2 xy = luisa::compute::dispatch_id().xy();
            luisa::compute::UInt id = ids->read(xy.y * buffers.width + xy.x);
            luisa::compute::Float4 color = luisa::compute::make_float4(.025f, .025f, .025f, 1.f);

            if_(id != NANITE_INVALID_ID, [&] 
            {
                luisa::compute::UInt cluster = id / NANITE_CLUSTER_TRIANGLES;
                luisa::compute::UInt inst = cluster_info->read(cluster).y;
                color = colors->read(inst);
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

            renderer::CAMERA->update();
            auto view = renderer::CAMERA->view();
            model::check(nanite_render(renderer::NANITE->get(), &view));

            renderer::luisa(SHADERS[0]);
            renderer::imgui();

            init::WINDOW->render_frame();

            if (++frame % 4u == 0u) {
                model::check(nanite_service(renderer::NANITE->get()));
            }
        }
        init::STREAM << luisa::compute::synchronize();

        for (Shader shader : SHADERS)
        {
            shader.unregister(init::WINDOW);
        }

        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
