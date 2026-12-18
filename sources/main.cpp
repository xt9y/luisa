#include "sources/init.h"
#include "sources/model.h"
#include "sources/cubemap.h"
#include "sources/cam.h"
#include <cstdint>
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

template<typename... Args>
struct Shader
{
    const char *name = nullptr;
    luisa::compute::Image<float> viewport_image;
    uint64_t viewport_texture = 0;
    uint64_t revision = UINT64_MAX;
    luisa::compute::Shader2D<luisa::compute::Image<float>, Args...> viewport_shader;

    template<typename... Values>
    auto dispatch(Values &&...values)
    {
        return viewport_shader(viewport_image, std::forward<Values>(values)...)
            .dispatch(viewport_image.size());
    }

    void unregister(luisa::compute::ImGuiWindow *&window)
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
    static luisa::compute::Context *CONTEXT = nullptr;
    static luisa::compute::Device GPU;
    static luisa::compute::Stream STREAM;
    static luisa::compute::ImGuiWindow::Config CONFIG;
    static luisa::compute::ImGuiWindow *WINDOW = nullptr;

    static constexpr int MAX_MODEL_COUNT = 4;
    static const char *MODEL_PATHS[MAX_MODEL_COUNT]{};
    static int MODEL_COUNT = 0;
    static luisa::uint2 RESOLUTION;

    static constexpr int MAX_SHADER_COUNT = 8;
    static Shader<> SHADERS[MAX_SHADER_COUNT];
    static Nanite *NANITE = nullptr;
    static Cubemap *CUBEMAP = nullptr;

    static void luisa(char **argv)
    {
        CONTEXT = new luisa::compute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(luisa::compute::StreamTag::GRAPHICS);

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

        WINDOW = new luisa::compute::ImGuiWindow(GPU, STREAM, "Luisa", CONFIG);

        WINDOW->with_context([] {
            ImGui::GetIO().ConfigWindowsResizeFromEdges = true;
        });
    }

    template<typename... Args, typename F>
    static Shader<Args...> shader(const char *name, F img_func)
    {
        luisa::compute::Image<float> image{};
        uint64_t texture = 0;

        if (name != nullptr)
            image = GPU.create_image<float>(luisa::compute::PixelStorage::BYTE4, RESOLUTION);

        // Compile before registering the texture.
        auto program = GPU.compile<2>(img_func);

        if (name != nullptr)
            texture = WINDOW->register_texture(
                image, luisa::compute::Sampler::linear_point_edge()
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
    static std::optional<nanite_camera> LAST_VIEW;
    static float LAST_LOD = -1.f;
    static uint64_t VISIBILITY_REVISION=0u,COLOR_REVISION=0u;
    static bool SHOW_CLUSTERS=false,SHOW_LOD=false;

    static void update()
    {
        CAMERA->update();
    }

    static void luisa()
    {
        auto view = CAMERA->view();
        auto same = [](const nanite_camera &a, const nanite_camera &b) {
            for (int i = 0; i < 3; ++i)
                if (a.position[i] != b.position[i] || a.forward[i] != b.forward[i] ||
                    a.right[i] != b.right[i] || a.up[i] != b.up[i] ||
                    a.render_center[i] != b.render_center[i] || a.render_axes[i] != b.render_axes[i])
                    return false;
            return a.near_plane == b.near_plane && a.tan_half_fov_y == b.tan_half_fov_y &&
                a.debug_render_cells == b.debug_render_cells &&
                a.debug_visibility_flags == b.debug_visibility_flags;
        };

        bool changed = !LAST_VIEW || !same(*LAST_VIEW, view) || LAST_LOD != init::NANITE->config.lod_pixels;

        // The entire scene is resident and immutable. Keep primary
        // visibility stable while exact reflection strips are restored.
        // F8 deliberately measures one real visibility pass, fenced only
        // for the capture; no per-frame synchronization is introduced.
        bool profile=ImGui::IsKeyPressed(ImGuiKey_F8,false);
        if (changed||profile) {
            if(profile)init::STREAM.synchronize();
            auto begin=profile?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
            model::check(nanite_render(init::NANITE->renderer, &view));
            if(profile){
                init::STREAM.synchronize();
                double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                const auto &vis=init::NANITE->renderer->generation->bindings->vis;
                std::fprintf(stderr,"[visibility-profile] fenced visibility %.2f ms | %s view | candidate %llu | submitted %llu | recovery %llu | stats %s\n",
                    ms,changed?"moving/changed":"unchanged",static_cast<unsigned long long>(vis.basic_pre_hzb_triangles),
                    static_cast<unsigned long long>(vis.basic_submitted_triangles),static_cast<unsigned long long>(vis.basic_recovery_triangles),vis.basic_stats_valid?"last completed sample":"unavailable");
                auto &sample=init::NANITE->renderer->generation->bindings->vis;
                sample.basic_pass_profile_valid=false;
                sample.basic_pass_profile_requested=true;
                model::check(nanite_render(init::NANITE->renderer,&view));
                const auto &passes=init::NANITE->renderer->generation->bindings->vis;
                if(passes.basic_pass_profile_valid){
                    const auto &t=passes.basic_pass_ms;
                    std::fprintf(stderr,"[visibility-stages] unchanged-view fenced segments: clear %.2f | selection %.2f | compact %.2f | raster %.2f | first HZB %.2f | recovery %.2f | final HZB %.2f | resolve/other %.2f ms (includes per-segment fence cost)\n",
                        t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7]);
                }
            }
            ++VISIBILITY_REVISION;
        }
        if(init::CUBEMAP->render(init::STREAM,view,changed||profile))++COLOR_REVISION;
        if(profile&&init::CUBEMAP->profile_shadows(init::STREAM,view))++COLOR_REVISION;
        LAST_VIEW = view;
        LAST_LOD = init::NANITE->config.lod_pixels;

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
            ImGui::Image(static_cast<ImTextureID>(shader.viewport_texture), {width, width * float(size.y) / float(size.x)});
    }

    static void imgui()
    {
        for (auto &shader : init::SHADERS)
        {
            if (!shader.name || !shader.viewport_texture)
                continue;

            auto index=&shader-init::SHADERS;
            if((index==1&&!SHOW_CLUSTERS)||(index==2&&!SHOW_LOD))continue;
            ImGui::SetNextWindowSize({640, 400}, ImGuiCond_Once);
            ImGui::SetNextWindowCollapsed(false, ImGuiCond_Once);

            if (ImGui::Begin(shader.name))
            {
                // Retain already generated viewport images until their source changes.
                // A collapsed window catches up on the next visible frame.
                if(index==3) {
                    auto size=init::CUBEMAP->image().size();
                    auto avail=ImGui::GetContentRegionAvail();
                    float width=std::min(avail.x,avail.y*float(size.x)/float(size.y));
                    if(width>0.f)ImGui::Image(static_cast<ImTextureID>(shader.viewport_texture),
                        {width,width*float(size.y)/float(size.x)});
                }else {
                    uint64_t revision=index==1||index==2?VISIBILITY_REVISION:COLOR_REVISION;
                    if(index>3||shader.revision!=revision) {
                        init::STREAM<<shader.dispatch();
                        shader.revision=revision;
                    }
                    image(shader);
                }
            }

            ImGui::End();
        }

        if (ImGui::Begin("Luisa"))
        {
            ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
            ImGui::Checkbox("Show clusters",&SHOW_CLUSTERS);
            ImGui::Checkbox("Show LOD",&SHOW_LOD);
            if (ImGui::SliderFloat("LOD", &init::NANITE->config.lod_pixels, .01f, 64.f))
            {
                nanite_set_lod_pixels(
                    init::NANITE->renderer,
                    init::NANITE->config.lod_pixels
                );
            }

            ImGui::Separator();
            auto &s = init::CUBEMAP->settings;
            ImGui::Checkbox("Sun", &s.sun_enabled);
            ImGui::ColorEdit3("Sun color", s.sun_color.data());
            ImGui::SliderFloat("Sun strength", &s.sun_strength, 0.f, 20.f);
            ImGui::SliderFloat("Sun azimuth", &s.sun_azimuth, 0.f, 360.f);
            ImGui::SliderFloat("Sun elevation", &s.sun_elevation, 0.f, 90.f);
            ImGui::SliderFloat("Reflectivity", &s.reflectivity, 0.f, 1.f);
            int materials = s.model_materials ? 0 : 1;
            if (ImGui::Combo("Materials", &materials, "Model materials\0Random materials\0"))
                s.model_materials = materials == 0;

            auto p = init::CUBEMAP->progress();
            char label[96];
            std::snprintf(label, sizeof(label), "Cubemap: %u/6 faces queued%s", p.faces, p.moving ? " (paused)" : "");
            ImGui::ProgressBar(float(p.faces)/6.f, ImVec2(-1.f, 0.f), label);

            if (s.sun_enabled)
                ImGui::ProgressBar(float(p.sun_rows)/float(cubemap::SUN_SIDE), ImVec2(-1.f,0.f), "Sun shadow bake");
            if (p.total_light_faces)
                ImGui::ProgressBar(float(p.light_faces)/float(p.total_light_faces), ImVec2(-1.f,0.f), "Emitter shadow bake");
            if (p.refining)
                ImGui::ProgressBar(float(p.exact_rows)/float(p.height), ImVec2(-1.f,0.f), "Refining exact lighting");
        }

        ImGui::End();
    }
}

namespace init
{
    static void renderer()
    {
        renderer::SCENE = new model::Scene(model::load_scene(MODEL_PATHS, MODEL_COUNT));

        NANITE = new Nanite();
        NANITE->config = nanite_default_config();
        NANITE->config.width = RESOLUTION.x;
        NANITE->config.height = RESOLUTION.y;
        NANITE->config.direct_visibility=1u;

        model::check(nanite_get_scene_info(renderer::SCENE->get(), &NANITE->info));
        renderer::SCENE_INFO = NANITE->info;

        NANITE->renderer = nanite_create(renderer::SCENE->get(), &GPU, &STREAM, &NANITE->config);
        model::check(bool(NANITE->renderer));

        CUBEMAP = new Cubemap(GPU, STREAM, NANITE->renderer, renderer::SCENE->materials());
        renderer::SCENE->reset();

        renderer::CAMERA = new Camera(::renderer::SCENE_INFO);
    }

    static void shaders()
    {
        SHADERS[0] = shader(nullptr, [](luisa::compute::ImageFloat image) {
            image.write(luisa::compute::dispatch_id().xy(), luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f));
        });

        auto buffers = nanite_get_buffers(NANITE->renderer);
        auto &ids = *static_cast<luisa::compute::Buffer<uint32_t> *>(buffers.id);
        auto &clusters = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(buffers.clusters);

        SHADERS[1] = shader("Nanite | Clusters", [&](luisa::compute::ImageFloat image) {
            auto xy = luisa::compute::dispatch_id().xy();
            luisa::compute::UInt pixel = xy.y * buffers.width + xy.x;
            luisa::compute::UInt id = buffers.visibility_image?
                (*static_cast<luisa::compute::Image<uint32_t> *>(buffers.visibility_image))->read(xy).x:ids->read(pixel);
            luisa::compute::Float3 rgb = luisa::compute::make_float3(.025f);

            luisa::compute::if_(id != NANITE_INVALID_ID, [&] {
                luisa::compute::UInt index = id / NANITE_CLUSTER_TRIANGLES;

                luisa::compute::if_(index < buffers.cluster_capacity, [&] {
                    auto cluster = clusters->read(index);
                    luisa::compute::UInt hash = cluster.x * 0x9e3779b9u + cluster.y + 1u;

                    hash ^= hash >> 16u;
                    hash *= 0x7feb352du;
                    hash ^= hash >> 15u;
                    hash *= 0x846ca68bu;
                    hash ^= hash >> 16u;

                    rgb = luisa::compute::make_float3(
                        luisa::compute::cast<float>(hash & 255u),
                        luisa::compute::cast<float>((hash >> 8u) & 255u),
                        luisa::compute::cast<float>((hash >> 16u) & 255u)
                    ) / 255.f * .8f + .2f;
                });
            });

            image.write(xy, luisa::compute::make_float4(rgb, 1.f));
        });
        
        auto &info = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(buffers.cluster_info);

        SHADERS[2] = shader("Nanite | LOD", [&](luisa::compute::ImageFloat image) {
            auto xy = luisa::compute::dispatch_id().xy();

            luisa::compute::UInt id = buffers.visibility_image?
                (*static_cast<luisa::compute::Image<uint32_t> *>(buffers.visibility_image))->read(xy).x:ids->read(xy.y*buffers.width+xy.x);
            luisa::compute::Float3 rgb = luisa::compute::make_float3(.025f);

            if_(id != NANITE_INVALID_ID, [&] {
                luisa::compute::UInt index = id / NANITE_CLUSTER_TRIANGLES;

                if_(index < buffers.cluster_capacity, [&] {
                    luisa::compute::UInt lod = info->read(index).z;

                    rgb = luisa::compute::make_float3(1.f);

                    if_(lod == 0u, [&] { rgb = luisa::compute::make_float3(0.f, 1.f, 0.f); });
                    if_(lod == 1u, [&] { rgb = luisa::compute::make_float3(1.f, 1.f, 0.f); });
                    if_(lod == 2u, [&] { rgb = luisa::compute::make_float3(1.f, .5f, 0.f); });
                    if_(lod == 3u, [&] { rgb = luisa::compute::make_float3(1.f, 0.f, 0.f); });
                    if_(lod == 4u, [&] { rgb = luisa::compute::make_float3(.7f, 0.f, 1.f); });
                    if_(lod == 5u, [&] { rgb = luisa::compute::make_float3(0.f, .5f, 1.f); });
                });
            });

            image.write(xy, make_float4(rgb, 1.f));
        });

        SHADERS[3].name="Cubemap";
        SHADERS[3].viewport_texture=WINDOW->register_texture(
            CUBEMAP->image(),luisa::compute::Sampler::linear_point_edge());
    }

    static void shutdown()
    {
        if (STREAM) STREAM.synchronize();
        if (WINDOW) for (auto &shader : SHADERS) shader.unregister(WINDOW);

        for (auto &shader : SHADERS) shader = {};

        delete CUBEMAP;
        CUBEMAP = nullptr;

        if (NANITE)
        {
            if (NANITE->renderer) nanite_destroy(NANITE->renderer);
            delete NANITE;
            NANITE = nullptr;
        }

        delete renderer::SCENE;
        delete renderer::CAMERA;
        delete WINDOW;

        WINDOW = nullptr;
        renderer::SCENE = nullptr;
        renderer::CAMERA = nullptr;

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
        if (argc > 1)
        {
            if (argc - 1 > init::MAX_MODEL_COUNT)
                std::fprintf(stderr, "Warning: MAX_MODEL_COUNT (%d) exceeded; ignoring extra models\n", init::MAX_MODEL_COUNT);
            init::MODEL_COUNT = std::min(argc - 1, init::MAX_MODEL_COUNT);
            for (int i = 0; i < init::MODEL_COUNT; ++i)
                init::MODEL_PATHS[i] = argv[i + 1];
        }
        else if (const char *path = std::getenv("LUISA_SCENE_PATH"); path && *path)
        {
            init::MODEL_PATHS[0] = path;
            init::MODEL_COUNT = 1;
        }
        if (!init::MODEL_COUNT)
            throw std::runtime_error("Usage: luisa <model.usd> [model.usd ...]");

        luisa::log_level_warning();

        init::luisa(argv);
        init::imgui();
        model::register_usd_plugins(argv[0]);
        init::renderer();
        init::shaders();

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            renderer::update();
            renderer::luisa();
            renderer::imgui();

            init::WINDOW->render_frame();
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
