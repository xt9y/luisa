#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace lcompute = luisa::compute;

template<typename... Args>
struct Shader
{
    const char *name = nullptr;
    lcompute::Image<float> viewport_image;
    uint64_t viewport_texture = 0;
    lcompute::Shader2D<lcompute::Image<float>, Args...> viewport_shader;

    template<typename... Values>
    auto dispatch(Values &&...values)
    {
        return viewport_shader(viewport_image, std::forward<Values>(values)...)
            .dispatch(viewport_image.size());
    }

    void unregister(lcompute::ImGuiWindow *&window)
    {
        if (viewport_texture != 0)
            window->unregister_texture(viewport_texture);

        viewport_texture = 0;
    }
};

typedef struct Nanite {
    nanite_scene_info info{};
    nanite_config config{};
    nanite_renderer *renderer = nullptr;

} Nanite;

namespace init
{
    static lcompute::Context *CONTEXT = nullptr;
    static lcompute::Device GPU;
    static lcompute::Stream STREAM;
    static lcompute::ImGuiWindow::Config CONFIG;
    static lcompute::ImGuiWindow *WINDOW = nullptr;

    static const char *MODEL_PATH = nullptr;
    static luisa::uint2 RESOLUTION;

    static constexpr int MAX_SHADER_COUNT = 2;
    static Shader<> SHADERS[MAX_SHADER_COUNT];
    static Nanite *NANITE = nullptr;

    static uint32_t env_uint(
        const char *name, uint32_t fallback, uint32_t lo, uint32_t hi)
    {
        const char *value = std::getenv(name);
        if (!value || !*value) return fallback;

        char *end = nullptr;
        unsigned long parsed = std::strtoul(value, &end, 10);

        if (end == value || *end != '\0' || parsed < lo || parsed > hi)
            throw std::runtime_error(std::string("Invalid ") + name);

        return static_cast<uint32_t>(parsed);
    }

    static void luisa(char **argv)
    {
        CONTEXT = new lcompute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(lcompute::StreamTag::GRAPHICS);

        auto config = nanite_default_config();
        RESOLUTION = luisa::make_uint2(config.width, config.height);
    }

    static void imgui()
    {
        CONFIG.size = luisa::make_uint2(1280u, 720u);
        CONFIG.vsync = false;
        CONFIG.resizable = true;
        CONFIG.dpi_aware = false;
        CONFIG.docking = false;
        CONFIG.multi_viewport = false;

        WINDOW = new lcompute::ImGuiWindow(GPU, STREAM, "Luisa", CONFIG);

        WINDOW->with_context([] {
            ImGui::GetIO().ConfigWindowsResizeFromEdges = true;
        });
    }

    template<typename... Args, typename F>
    static Shader<Args...> shader(const char *name, F img_func)
    {
        lcompute::Image<float> image{};
        uint64_t texture = 0;

        if (name != nullptr)
            image = GPU.create_image<float>(lcompute::PixelStorage::BYTE4, RESOLUTION);

        // Compile before registering the texture.
        auto program = GPU.compile<2>(img_func);

        if (name != nullptr)
            texture = WINDOW->register_texture(
                image, lcompute::Sampler::linear_point_edge()
            );

        return Shader<Args...>{
            .name = name,
            .viewport_image = std::move(image),
            .viewport_texture = texture,
            .viewport_shader = std::move(program),
        };
    }
}

namespace renderer
{
    static model::Scene *SCENE = nullptr;
    static nanite_scene_info SCENE_INFO{};
    static Camera *CAMERA = nullptr;
    static uint32_t FRAME = 0, FRAME_LIMIT = 0;

    static void controls()
    {
        if (ImGui::Begin("Debug"))
        {
            ImGui::Text("%u x %u | %.1f FPS",
                init::RESOLUTION.x, init::RESOLUTION.y, ImGui::GetIO().Framerate);
            ImGui::Text("%zu clusters | %zu resident pages",
                SCENE_INFO.clusters, SCENE_INFO.pages);

            auto &config = init::NANITE->config;

            if (ImGui::SliderFloat("LOD", &config.lod_pixels, .5f, 16.f))
                nanite_set_lod_pixels(init::NANITE->renderer, config.lod_pixels);
        }
        ImGui::End();
    }

    static void update()
    {
        if (!FRAME_LIMIT) CAMERA->update();
    }

    static void luisa()
    {
        auto view = CAMERA->view();
        model::check(nanite_render(init::NANITE->renderer, &view));

        auto &target = init::WINDOW->framebuffer();
        init::STREAM << init::SHADERS[0].viewport_shader(target).dispatch(target.size());
    }

    template<typename... Args>
    static void image(Shader<Args...> &shader)
    {
        auto size = shader.viewport_image.size();
        auto avail = ImGui::GetContentRegionAvail();
        float width = std::min(avail.x, avail.y * float(size.x) / float(size.y));

        if (width > 0.f)
            ImGui::Image(static_cast<ImTextureID>(shader.viewport_texture),
                {width, width * float(size.y) / float(size.x)});
    }

    static void nanite()
    {
        auto &shader = init::SHADERS[1];

        if (ImGui::Begin(shader.name))
        {
            init::STREAM << shader.dispatch();
            image(shader);
        }
        ImGui::End();
    }

    static void imgui()
    {
        nanite();
        controls();
    }
}

namespace init
{
    static void renderer()
    {
        ::renderer::SCENE = new model::Scene(model::load_scene(MODEL_PATH));

        NANITE = new Nanite();
        auto &config = NANITE->config;
        config = nanite_default_config();
        config.width = RESOLUTION.x;
        config.height = RESOLUTION.y;

        auto scene = ::renderer::SCENE->get();
        model::check(nanite_get_scene_info(scene, &NANITE->info));
        ::renderer::SCENE_INFO = NANITE->info;

        NANITE->renderer = nanite_create(scene, &GPU, &STREAM, &config);
        model::check(bool(NANITE->renderer));
        ::renderer::SCENE->reset();

        ::renderer::CAMERA = new Camera(::renderer::SCENE_INFO);
    }

    static void shaders()
    {
        SHADERS[0] = shader(nullptr, [](lcompute::ImageFloat image) {
            image.write(lcompute::dispatch_id().xy(), lcompute::make_float4(0.f, 0.f, 0.f, 1.f));
        });

        auto buffers = nanite_get_buffers(NANITE->renderer);
        auto &ids = *static_cast<lcompute::Buffer<uint32_t> *>(buffers.id);
        auto &clusters = *static_cast<lcompute::Buffer<luisa::uint4> *>(buffers.clusters);
        auto &depth = *static_cast<lcompute::Buffer<uint32_t> *>(buffers.depth);

        const char *mode = std::getenv("NANITE_PREVIEW_MODE");
        const bool depth_view = mode && std::strcmp(mode, "depth") == 0;

        SHADERS[1] = shader("Nanite | Cluster visibility", [&](lcompute::ImageFloat image) {
            auto xy = lcompute::dispatch_id().xy();
            lcompute::UInt pixel = xy.y * buffers.width + xy.x;
            lcompute::UInt id = ids->read(pixel);
            lcompute::Float3 rgb = lcompute::make_float3(.025f);

            lcompute::if_(id != NANITE_INVALID_ID, [&] {
                lcompute::UInt index = id / NANITE_CLUSTER_TRIANGLES;

                lcompute::if_(index < buffers.cluster_capacity, [&] {
                    if (depth_view)
                    {
                        lcompute::Float z = 1.f / (1.f + lcompute::max(lcompute::as<float>(depth->read(pixel)), 0.f));
                        rgb = lcompute::make_float3(z, z, z);
                    }
                    else
                    {
                        auto cluster = clusters->read(index);
                        lcompute::UInt hash = cluster.x * 0x9e3779b9u + cluster.y + 1u;

                        hash ^= hash >> 16u;
                        hash *= 0x7feb352du;
                        hash ^= hash >> 15u;
                        hash *= 0x846ca68bu;
                        hash ^= hash >> 16u;

                        rgb = lcompute::make_float3(
                            lcompute::cast<float>(hash & 255u),
                            lcompute::cast<float>((hash >> 8u) & 255u),
                            lcompute::cast<float>((hash >> 16u) & 255u)
                        ) / 255.f * .8f + .2f;
                    }
                });
            });

            image.write(xy, lcompute::make_float4(rgb, 1.f));
        });
    }

    static void shutdown()
    {
        if (STREAM) STREAM.synchronize();

        if (WINDOW)
            for (auto &shader : SHADERS) shader.unregister(WINDOW);

        for (auto &shader : SHADERS) shader = {};

        if (NANITE)
        {
            if (NANITE->renderer) nanite_destroy(NANITE->renderer);
            delete NANITE;
            NANITE = nullptr;
        }

        delete ::renderer::SCENE;
        delete ::renderer::CAMERA;
        delete WINDOW;

        WINDOW = nullptr;
        ::renderer::SCENE = nullptr;
        ::renderer::CAMERA = nullptr;

        STREAM = {};
        GPU = {};
        delete CONTEXT;
        CONTEXT = nullptr;
    }
}

int main(int argc, char **argv)
{
    try
    {
        init::MODEL_PATH = argc > 1 ? argv[1] : std::getenv("LUISA_SCENE_PATH");
        if (!init::MODEL_PATH || !*init::MODEL_PATH)
            init::MODEL_PATH = "JungleRuins/USD/JungleRuins_Karma.usda";

        ::renderer::FRAME_LIMIT = init::env_uint("NANITE_BENCHMARK_FRAMES", 0u, 1u, UINT32_MAX);
        luisa::log_level_warning();

        init::luisa(argv);
        init::imgui();
        model::register_usd_plugins(argv[0]);
        init::renderer();
        init::shaders();

        while (!init::WINDOW->should_close() &&
               (!renderer::FRAME_LIMIT || renderer::FRAME < renderer::FRAME_LIMIT))
        {
            init::WINDOW->prepare_frame();

            renderer::update();
            renderer::luisa();
            renderer::imgui();

            init::WINDOW->render_frame();
            ++renderer::FRAME;
        }

        init::shutdown();
        return 0;
    }
    catch (const std::bad_alloc &)
    {
        std::fprintf(stderr, "Not enough free memory to load the complete model\n");
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
    }

    init::shutdown();
    return 1;
}
