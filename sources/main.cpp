#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <memory>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#if NANITE_DEBUG_TIMING
#include <chrono>
#include <string>
#endif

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

    
    const char* MODEL_PATH = "JungleRuins/USD/JungleRuins_Karma.usda";
    //const char* MODEL_PATH = "../sponza.usdc";
    const int MAX_SHADER_COUNT = 8;

    Shader SHADERS[init::MAX_SHADER_COUNT];
    Nanite *NANITE;

#if NANITE_DEBUG_TIMING
    using debug_clock = std::chrono::steady_clock;

    static std::ofstream TIMING_CSV;

    static double elapsed_ms(
        debug_clock::time_point begin, debug_clock::time_point end)
    {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    }

    static void enable_gpu_timeline()
    {
        if (const char *disabled = std::getenv("NANITE_DISABLE_GPU_TIMELINE");
            disabled && disabled[0] != '\0' && disabled[0] != '0')
            return;
#ifdef _WIN32
        _putenv_s("LUISA_VK_GPU_TIMELINE_PATH", "build/nanite-gpu-timing.jsonl");
#else
        setenv("LUISA_VK_GPU_TIMELINE_PATH", "build/nanite-gpu-timing.jsonl", 1);
#endif
    }

    static void timeline_label(const char *name, uint64_t handle)
    {
        std::string query = "vk_timeline_label:shader:" +
            std::to_string(handle) + ":" + name;
        (void)GPU.query(luisa::string_view{query});
    }

    static void timeline_mark(const std::string &name)
    {
        std::string query = "vk_timeline_mark:" + name;
        (void)GPU.query(luisa::string_view{query});
    }
#endif

    static void luisa(char **argv)
    {
        CONTEXT = new luisa::compute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(luisa::compute::StreamTag::GRAPHICS);

    }

    static void imgui()
    {
        CONFIG.size = luisa::compute::make_uint2(1280u, 720u);
        CONFIG.vsync = false;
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
        if (ImGui::SliderFloat("LOD", &init::NANITE->config.lod_pixels, .5f, 16.f))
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
#if NANITE_DEBUG_TIMING
        float debug_lod_pixels = 0.f;
        if (const char *lod = std::getenv("NANITE_DEBUG_LOD_PIXELS"))
        {
            char *end = nullptr;
            const float pixels = std::strtof(lod, &end);
            if (end != lod && *end == '\0' && std::isfinite(pixels) && pixels > 0.f)
                debug_lod_pixels = pixels;
        }
#endif
        model::check(nanite_get_scene_info(renderer::SCENE->get(), &renderer::SCENE_INFO));
        model::check(nanite_get_scene_info(renderer::SCENE->get(), &init::NANITE->info));

        init::NANITE->renderer = nanite_create(
            renderer::SCENE->get(),
            &init::GPU,
            &init::STREAM,
            &init::NANITE->config
        );
        
        model::check(bool(init::NANITE->renderer));
#if NANITE_DEBUG_TIMING
        if (debug_lod_pixels > 0.f) {
            init::NANITE->config.lod_pixels = debug_lod_pixels;
            nanite_set_lod_pixels(init::NANITE->renderer, debug_lod_pixels);
        }
#endif
        renderer::SCENE->reset();
        renderer::CAMERA = new Camera(renderer::SCENE_INFO);
    }
};

int main(int, char **argv)
{
    try
    {
        luisa::log_level_warning();
#if NANITE_DEBUG_TIMING
        init::enable_gpu_timeline();
#endif
        init::luisa(argv);
        init::imgui();
        model::register_usd_plugins(argv[0]);
        init::renderer(); 

        auto buffers = nanite_get_buffers(init::NANITE->renderer);
        auto &ids = *static_cast<luisa::compute::Buffer<uint> *>(buffers.id);
        auto &clusters = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(
            buffers.clusters);

        init::SHADERS[0] = init::shader(nullptr, [](luisa::compute::ImageFloat image) {
            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f)
            );
        });
#if NANITE_DEBUG_TIMING
        init::timeline_label("FrameClear", init::SHADERS[0].viewport_shader.handle());
#endif

        init::SHADERS[2] = init::shader("Nanite", [&](luisa::compute::ImageFloat image) {
            luisa::compute::UInt2 xy = luisa::compute::dispatch_id().xy();
            luisa::compute::UInt id = ids->read(xy.y * buffers.width + xy.x);
            luisa::compute::Float4 color = luisa::compute::make_float4(.025f, .025f, .025f, 1.f);

            if_(id != NANITE_INVALID_ID, [&]
            {
                luisa::compute::UInt cluster_index = id / NANITE_CLUSTER_TRIANGLES;
                luisa::compute::UInt4 cluster = clusters->read(cluster_index);
                luisa::compute::UInt hash =
                    cluster.x * 0x9e3779b9u + cluster.y + 1u;

                hash ^= hash >> 16u;
                hash *= 0x7feb352du;
                hash ^= hash >> 15u;
                hash *= 0x846ca68bu;
                hash ^= hash >> 16u;

                luisa::compute::Float3 rgb = make_float3(
                    cast<float>(hash & 255u),
                    cast<float>((hash >> 8u) & 255u),
                    cast<float>((hash >> 16u) & 255u)
                ) / 255.f;

                color = luisa::compute::make_float4(rgb * .8f + .2f, 1.f);
            });

            image.write(xy, color);
        });
#if NANITE_DEBUG_TIMING
        init::timeline_label("NanitePreview", init::SHADERS[2].viewport_shader.handle());
        init::TIMING_CSV.open("build/nanite-frame-timing.csv", std::ios::out | std::ios::trunc);
        if (!init::TIMING_CSV)
            throw std::runtime_error("Could not create build/nanite-frame-timing.csv");
        init::TIMING_CSV
            << "frame,fps,lod_pixels,frame_total_cpu_ms,prepare_frame_cpu_ms,camera_cpu_ms,"
               "nanite_render_cpu_ms,nanite_chunk_cull_cpu_ms,nanite_instance_lod_cpu_ms,"
               "nanite_command_build_cpu_ms,nanite_stream_submit_cpu_ms,"
               "frame_clear_submit_cpu_ms,imgui_cpu_ms,render_frame_cpu_ms,"
               "page_service_cpu_ms,visible_chunks,visible_instances,selected_clusters,"
               "initial_visible_clusters,recovered_clusters,"
               "cluster_overflow,requested_pages,indexed_reference_draws,"
               "indexed_reference_triangles\n";
#endif

        uint frame = 0;

        while (!init::WINDOW->should_close())
        {
#if NANITE_DEBUG_TIMING
            const auto frame_begin = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/begin");
#endif
            init::WINDOW->prepare_frame();
#if NANITE_DEBUG_TIMING
            const auto prepare_done = init::debug_clock::now();
#endif

            renderer::CAMERA->update();
            auto view = renderer::CAMERA->view();
#if NANITE_DEBUG_TIMING
            const auto camera_done = init::debug_clock::now();
#endif
            model::check(nanite_render(init::NANITE->renderer, &view));
#if NANITE_DEBUG_TIMING
            const auto nanite_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/nanite");
#endif

            renderer::luisa(init::SHADERS[0]);
#if NANITE_DEBUG_TIMING
            const auto clear_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/clear");
#endif
            renderer::imgui();
#if NANITE_DEBUG_TIMING
            const auto imgui_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/imgui");
#endif

            init::WINDOW->render_frame();
#if NANITE_DEBUG_TIMING
            const auto render_frame_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/present");
#endif

            if (++frame % 4u == 0u)
            {
                model::check(nanite_service(init::NANITE->renderer));
#if NANITE_DEBUG_TIMING
                init::timeline_mark("frame=" + std::to_string(frame) + "/page_service");
#endif
            }
#if NANITE_DEBUG_TIMING
            const auto frame_done = init::debug_clock::now();
            nanite_debug_timings timings{};
            model::check(nanite_get_debug_timings(init::NANITE->renderer, &timings));
            init::TIMING_CSV
                << frame << ','
                << std::fixed << std::setprecision(3)
                << ImGui::GetIO().Framerate << ','
                << init::NANITE->config.lod_pixels << ','
                << init::elapsed_ms(frame_begin, frame_done) << ','
                << init::elapsed_ms(frame_begin, prepare_done) << ','
                << init::elapsed_ms(prepare_done, camera_done) << ','
                << timings.cpu_render_api_ms << ','
                << timings.cpu_chunk_cull_ms << ','
                << timings.cpu_instance_lod_ms << ','
                << timings.cpu_command_build_ms << ','
                << timings.cpu_stream_submit_ms << ','
                << init::elapsed_ms(nanite_done, clear_done) << ','
                << init::elapsed_ms(clear_done, imgui_done) << ','
                << init::elapsed_ms(imgui_done, render_frame_done) << ','
                << timings.cpu_page_service_ms << ','
                << timings.visible_chunks << ','
                << timings.visible_instances << ','
                << timings.selected_clusters << ','
                << timings.initial_visible_clusters << ','
                << timings.recovered_clusters << ','
                << timings.cluster_overflow << ','
                << timings.requested_pages << ','
                << timings.indexed_reference_draws << ','
                << timings.indexed_reference_triangles << '\n';
            if ((frame % 60u) == 0u) init::TIMING_CSV.flush();
            if ((frame % 600u) == 0u)
                (void)init::GPU.query("vk_timeline_flush");
#endif
        }
        init::STREAM << luisa::compute::synchronize();
#if NANITE_DEBUG_TIMING
        init::timeline_mark("app/shutdown");
        (void)init::GPU.query("vk_timeline_flush");
        init::TIMING_CSV.flush();
#endif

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
