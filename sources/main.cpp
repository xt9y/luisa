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

typedef struct Nanite {
    nanite_scene_info info{};
    nanite_config config;
    nanite_renderer *renderer;

} Nanite;

namespace init
{
    luisa::compute::Context *CONTEXT;
    luisa::compute::Device GPU;
    luisa::compute::Stream STREAM;
    luisa::compute::ImGuiWindow::Config CONFIG;
    luisa::compute::ImGuiWindow *WINDOW;

    
    const char* MODEL_PATH = "../sponza.glb";
    const int MAX_SHADER_COUNT = 8;

    Shader SHADERS[init::MAX_SHADER_COUNT];
    Nanite *NANITE;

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

namespace renderer
{

    model::Scene *SCENE;
    nanite_scene_info SCENE_INFO;
    Camera *CAMERA;

    static void luisa(Shader shader)
    {
        init::STREAM << shader.dispatch();
    }

    static void setup_camera() 
    {
        renderer::CAMERA = new Camera(renderer::SCENE_INFO);
    }

    static void imgui()
    {
        for (Shader shader : init::SHADERS) {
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
        if (ImGui::SliderFloat(
            "Nanite LOD",
            &init::NANITE->config.lod_pixels,
            .5f, 16.f))
        {
            nanite_set_lod_pixels(
                init::NANITE->renderer,
                init::NANITE->config.lod_pixels
            );
        }
        ImGui::End();
    }
};

namespace init
{
    static void renderer() 
    {
        renderer::SCENE = new model::Scene(model::load_scene(init::MODEL_PATH));    
        init::NANITE = new Nanite();

        init::NANITE->config = nanite_default_config();
        model::check(nanite_get_scene_info(renderer::SCENE->get(), &renderer::SCENE_INFO));
        model::check(nanite_get_scene_info(renderer::SCENE->get(), &init::NANITE->info));

        init::NANITE->renderer = nanite_create(
            renderer::SCENE->get(),
            &init::GPU,
            &init::STREAM,
            &init::NANITE->config
        );
        
        model::check(bool(init::NANITE->renderer));
        renderer::SCENE->reset();
        renderer::CAMERA = new Camera(renderer::SCENE_INFO);
    }
};

int main(int, char **argv)
{
    try
    {

        init::luisa(argv);
        init::imgui();
        init::renderer(); 

        auto buffers = nanite_get_buffers(init::NANITE->renderer);
        auto &ids = *static_cast<luisa::compute::Buffer<uint> *>(buffers.id);
        auto &cluster_info = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(buffers.cluster_info);
        auto &colors = *static_cast<luisa::compute::Buffer<luisa::float4> *>(buffers.colors);

        init::SHADERS[1] = init::shader("Geometry", [&](luisa::compute::ImageFloat image) 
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

        init::SHADERS[0] = init::shader(nullptr, [](luisa::compute::ImageFloat image){
            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f)
            );
        });

        init::SHADERS[2] = init::shader("Nanite", [&](luisa::compute::ImageFloat image)
        {
            using namespace luisa::compute;

            UInt2 xy = dispatch_id().xy();
            UInt id = ids->read(xy.y * buffers.width + xy.x);

            Float4 color = make_float4(.025f, .025f, .025f, 1.f);

            if_(id != NANITE_INVALID_ID, [&]
            {
                UInt cluster = id / NANITE_CLUSTER_TRIANGLES;

                UInt hash = cluster + 1u;

                hash ^= hash >> 16u;
                hash *= 0x7feb352du;
                hash ^= hash >> 15u;
                hash *= 0x846ca68bu;
                hash ^= hash >> 16u;

                Float3 rgb = make_float3(
                    cast<float>(hash & 255u),
                    cast<float>((hash >> 8u) & 255u),
                    cast<float>((hash >> 16u) & 255u)
                ) / 255.f;

                color = make_float4(rgb * .8f + .2f, 1.f);
            });

            image.write(xy, color);
        });

        uint frame = 0;

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            renderer::CAMERA->update();
            auto view = renderer::CAMERA->view();
            model::check(nanite_render(init::NANITE->renderer, &view));

            renderer::luisa(init::SHADERS[0]);
            renderer::imgui();

            init::WINDOW->render_frame();

            if (++frame % 4u == 0u) {
                model::check(nanite_service(init::NANITE->renderer));
            }
        }
        init::STREAM << luisa::compute::synchronize();

        for (Shader shader : init::SHADERS)
        {
            shader.unregister(init::WINDOW);
        }

        delete init::NANITE;
        delete renderer::SCENE;
        delete renderer::CAMERA;

        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
