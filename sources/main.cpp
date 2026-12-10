#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <memory>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono>
#include <future>
#include <thread>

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
    nanite_renderer *renderer{};

} Nanite;

namespace init
{
    luisa::compute::Context *CONTEXT;
    luisa::compute::Device GPU;
    luisa::compute::Stream STREAM;
    luisa::compute::ImGuiWindow::Config CONFIG;
    luisa::compute::ImGuiWindow *WINDOW;

    
    const char* MODEL_PATH = "JungleRuins/USD/JungleRuins_Karma.usda";
    //const char* MODEL_PATH = "Sponza/NewSponza_Main_USD_Yup_003.usda";
    const int MAX_SHADER_COUNT = 8;

    Shader SHADERS[init::MAX_SHADER_COUNT];
    Nanite *NANITE;
    struct PreparedRegion {
        openusd::Region region;
        std::shared_ptr<openusd::RegionalReader> reader;
        std::shared_ptr<model::Scene> scene;
        double milliseconds{};
    };
    float REGION_RADIUS = 0.f;
    openusd::Region ACTIVE_REGION{};
    std::array<float, 3> REQUEST_CENTER{};
    std::shared_ptr<openusd::RegionalReader> REGION_READER;
    std::shared_ptr<model::Scene> ACTIVE_SOURCE;
    std::future<PreparedRegion> REGION_JOB;
    std::string REGION_STATUS;
    bool EXPLICIT_SPAWN = false;

    static void request_region(std::array<float, 3> center, float radius)
    {
        if (REGION_JOB.valid()) return;
        REQUEST_CENTER = center;
        const openusd::Region region{center, radius};
        const bool infer_spawn = !EXPLICIT_SPAWN && !ACTIVE_SOURCE && radius > 0.f;
        REGION_STATUS = "Preparing nearby USD geometry";
        const std::string path = MODEL_PATH;
        REGION_JOB = std::async(std::launch::async,
            [region, path, infer_spawn, reader = REGION_READER, previous = ACTIVE_SOURCE]() mutable {
                const auto begin = std::chrono::steady_clock::now();
                std::shared_ptr<model::Scene> scene;
                if (region.radius > 0.f) {
                    if (!reader)
                        reader = std::make_shared<openusd::RegionalReader>(path.c_str());
                    scene = std::make_shared<model::Scene>(reader, region, previous);
                } else {
                    scene = std::make_shared<model::Scene>(path);
                }
                auto actual = region;
                try {
                    scene->prepare();
                } catch (const std::exception &error) {
                    if (!infer_spawn || std::string(error.what()) !=
                        "USD stage contains no supported UsdGeomMesh instances")
                        throw;
                    actual.center = reader->suggest_start();
                    scene = std::make_shared<model::Scene>(reader, actual);
                    scene->prepare();
                }
                return PreparedRegion{actual, std::move(reader), std::move(scene),
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - begin).count()};
            });
    }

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
                luisa::compute::PixelStorage::BYTE4,
                init::NANITE->config.width, init::NANITE->config.height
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
        if (init::REGION_RADIUS > 0.f) {
            ImGui::Text("Resident region: %.0f / %.0f m",
                init::ACTIVE_REGION.radius, init::REGION_RADIUS);
            ImGui::TextUnformatted(init::REGION_STATUS.c_str());
        }
        const float actual_radius = nanite_get_effective_streaming_radius(init::NANITE->renderer);
        if (actual_radius != init::NANITE->config.streaming_radius)
            ImGui::Text("Capacity-limited render radius: %.1f m", actual_radius);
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
    static bool renderer(bool benchmark)
    {
        init::NANITE = new Nanite();
        REGION_RADIUS = benchmark ? 0.f : 32.f;
        if (const char *value = std::getenv("NANITE_REGION_RADIUS"); value && *value) {
            char *end = nullptr;
            REGION_RADIUS = std::strtof(value, &end);
            if (end == value || *end != '\0' ||
                !std::isfinite(REGION_RADIUS) || REGION_RADIUS < 0.f)
                throw std::runtime_error("Invalid NANITE_REGION_RADIUS");
        }
        std::array<float, 3> spawn{};
        if (const char *value = std::getenv("NANITE_START_POSITION"); value && *value) {
            EXPLICIT_SPAWN = true;
            const char *cursor = value;
            for (size_t i = 0; i < spawn.size(); ++i) {
                char *end = nullptr;
                spawn[i] = std::strtof(cursor, &end);
                if (end == cursor || !std::isfinite(spawn[i]) ||
                    (i + 1u < spawn.size() ? *end != ',' : *end != '\0'))
                    throw std::runtime_error("NANITE_START_POSITION must be x,y,z");
                cursor = end + (i + 1u < spawn.size() ? 1u : 0u);
            }
        }

        init::NANITE->config = nanite_default_config();
        // Full-world mode retains the old safe default; the regional
        // importer already bounds geometry and needs no spherical cutoff.
        init::NANITE->config.streaming_radius = REGION_RADIUS > 0.f ? 0.f : 100.f;
        auto render_extent = [](const char *name, uint32_t fallback) {
            const char *value = std::getenv(name);
            if (!value || !*value) return fallback;
            char *end = nullptr;
            const unsigned long n = std::strtoul(value, &end, 10);
            if (end == value || *end != '\0' || n == 0u || n > 16384u)
                throw std::runtime_error(std::string("Invalid render extent: ") + name);
            return static_cast<uint32_t>(n);
        };
        init::NANITE->config.width = render_extent(
            "NANITE_RENDER_WIDTH", init::NANITE->config.width);
        init::NANITE->config.height = render_extent(
            "NANITE_RENDER_HEIGHT", init::NANITE->config.height);
        // Optional explicit radius, including in non-profiling builds.
        // Zero (the default) retains all frustum-visible distant geometry.
        if (const char *radius = std::getenv("NANITE_STREAMING_RADIUS");
            radius && *radius) {
            char *end = nullptr;
            const float value = std::strtof(radius, &end);
            if (end == radius || *end != '\0' || !std::isfinite(value) || value < 0.f)
                throw std::runtime_error("Invalid NANITE_STREAMING_RADIUS");
            init::NANITE->config.streaming_radius = value;
        }
#if NANITE_DEBUG_TIMING
        if (const char *capacity = std::getenv(
                "NANITE_DEBUG_VISIBLE_CAPACITY")) {
            char *end = nullptr;
            const unsigned long value = std::strtoul(capacity, &end, 10);
            if (end == capacity || *end != '\0' || value == 0u ||
                value > 4'194'240u)
                throw std::runtime_error(
                    "NANITE_DEBUG_VISIBLE_CAPACITY must be between 1 and 4194240");
            init::NANITE->config.visible_cluster_capacity =
                static_cast<uint32_t>(value);
        }
        float debug_lod_pixels = 0.f;
        if (const char *lod = std::getenv("NANITE_DEBUG_LOD_PIXELS"))
        {
            char *end = nullptr;
            const float pixels = std::strtof(lod, &end);
            if (end != lod && *end == '\0' && std::isfinite(pixels) && pixels > 0.f)
                debug_lod_pixels = pixels;
        }
        float debug_streaming_radius = -1.f;
        if (const char *radius = std::getenv("NANITE_DEBUG_STREAMING_RADIUS"))
        {
            char *end = nullptr;
            const float value = std::strtof(radius, &end);
            if (end != radius && *end == '\0' && std::isfinite(value) && value >= 0.f)
                debug_streaming_radius = value;
        }
#endif
        const auto start = std::chrono::steady_clock::now();
        float boot_radius = std::min(REGION_RADIUS, 8.f);
        if (const char *value = std::getenv("NANITE_BOOT_RADIUS"); value && *value) {
            char *end = nullptr;
            const float requested = std::strtof(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(requested) || requested <= 0.f)
                throw std::runtime_error("Invalid NANITE_BOOT_RADIUS");
            boot_radius = std::min(REGION_RADIUS, requested);
        }
        request_region(spawn, boot_radius);
        while (REGION_JOB.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
            if (WINDOW->should_close()) return false;
            WINDOW->prepare_frame();
            ImGui::Begin("Loading scene");
            ImGui::TextUnformatted(REGION_STATUS.c_str());
            ImGui::Text("CPU preparation: %.1f s", std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count());
            ImGui::End();
            WINDOW->render_frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
        auto prepared = REGION_JOB.get();
        REGION_READER = std::move(prepared.reader);
        ACTIVE_SOURCE = prepared.scene;
        ACTIVE_REGION = prepared.region;
        REQUEST_CENTER = ACTIVE_REGION.center;
        spawn = ACTIVE_REGION.center;
        model::check(nanite_get_scene_info(prepared.scene->get(), &renderer::SCENE_INFO));
        init::NANITE->info = renderer::SCENE_INFO;
        std::fprintf(stderr, "[nanite] initial region CPU preparation %.1f ms\n", prepared.milliseconds);
        const auto gpu_begin = std::chrono::steady_clock::now();
        init::NANITE->renderer = nanite_create(
            prepared.scene->get(),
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
        if (debug_streaming_radius >= 0.f) {
            init::NANITE->config.streaming_radius = debug_streaming_radius;
            nanite_set_streaming_radius(
                init::NANITE->renderer, debug_streaming_radius);
        }
#endif
        std::fprintf(stderr, "[nanite] initial GPU setup %.1f ms\n",
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - gpu_begin).count());
        renderer::CAMERA = new Camera(renderer::SCENE_INFO);
        if (REGION_RADIUS > 0.f) {
            // Keep the first view inside the requested horizontal region.
            auto &pos = renderer::CAMERA->pos;
            pos.x = spawn[0];
            pos.z = spawn[2] + std::min(ACTIVE_REGION.radius * .2f, 4.f);
            if (EXPLICIT_SPAWN)
                pos = luisa::make_float3(spawn[0], spawn[1], spawn[2]);
        } else if (EXPLICIT_SPAWN) {
            renderer::CAMERA->pos = luisa::make_float3(spawn[0], spawn[1], spawn[2]);
        }
        REGION_STATUS = "Ready";
        return true;
    }
};

static Shader create_nanite_preview(nanite_renderer *target)
{
        auto buffers = nanite_get_buffers(target);
        auto &ids = *static_cast<luisa::compute::Buffer<uint> *>(buffers.id);
        auto &clusters = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(
            buffers.clusters);
        auto &cluster_info = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(
            buffers.cluster_info);
        auto &counts = *static_cast<luisa::compute::Buffer<uint> *>(buffers.counts);
        auto &depth = *static_cast<luisa::compute::Buffer<uint> *>(buffers.depth);
        auto &page_table = *static_cast<luisa::compute::Buffer<uint> *>(buffers.page_table);
        auto &page_pool = *static_cast<luisa::compute::Buffer<luisa::uint4> *>(buffers.page_pool);
        auto &transforms = *static_cast<luisa::compute::Buffer<luisa::float4> *>(buffers.transforms);
        const uint cluster_capacity = static_cast<uint>(clusters.size());
        const uint page_count = static_cast<uint>(page_table.size());
        const uint pool_clusters = static_cast<uint>(page_pool.size() / NANITE_WORDS_PER_CLUSTER);
        const uint transform_count = static_cast<uint>(transforms.size() / 3u);
        const char *preview = std::getenv("NANITE_PREVIEW_MODE");
        const bool validation_preview = preview && std::strcmp(preview, "validation") == 0;
        const bool depth_preview = preview && std::strcmp(preview, "depth") == 0;
        const bool lod_preview = preview && std::strcmp(preview, "lod") == 0;

        return init::shader("Nanite", [&](luisa::compute::ImageFloat image) {
            using namespace luisa::compute;
            UInt2 xy = dispatch_id().xy();
            UInt pixel = xy.y * buffers.width + xy.x;
            UInt id = ids->read(pixel);
            Float4 background = make_float4(.025f, .025f, .025f, 1.f);
            Float4 invalid = make_float4(1.f, 0.f, 1.f, 1.f);
            Float4 color = background;

            if_(id != NANITE_INVALID_ID, [&] {
                UInt cluster_index = id / NANITE_CLUSTER_TRIANGLES;
                UInt triangle_index = id % NANITE_CLUSTER_TRIANGLES;
                UInt limit = cluster_capacity;
                if (buffers.frame_local_clusters)
                    limit = min(limit, counts->read(0u));
                color = invalid;
                if_(cluster_index < limit, [&] {
                    UInt4 cluster = clusters->read(cluster_index);
                    UInt4 info = cluster_info->read(cluster_index);
                    Bool valid = triangle_index < info.x;
                    if (validation_preview) {
                        UInt z = depth->read(pixel);
                        valid = valid & (z > 0u) & (z < 0x7f800000u) &
                            (info.y < transform_count) & (cluster.x < page_count);
                        if_(valid, [&] {
                            UInt slot = page_table->read(cluster.x);
                            valid = (slot < pool_clusters) &
                                (cluster.y < pool_clusters - slot);
                        });
                    }
                    if_(valid, [&] {
                        if (validation_preview) {
                            color = make_float4(.1f, .85f, .25f, 1.f);
                        } else if (depth_preview) {
                            Float z = as<float>(depth->read(pixel));
                            Float v = 1.f / (1.f + max(z, 0.f));
                            color = make_float4(v, v, v, 1.f);
                        } else if (lod_preview) {
                            Float v = min(cast<float>(info.z) / 12.f, 1.f);
                            color = make_float4(v, 1.f - v, .25f, 1.f);
                        } else {
                            UInt hash = cluster.x * 0x9e3779b9u + cluster.y + 1u;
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
                        }
                    });
                });
            }).else_([&] {
                if (validation_preview)
                    if_(depth->read(pixel) != 0x7f800000u, [&] {
                        color = invalid;
                    });
            });

            image.write(xy, color);
        });
}

static void service_world_region()
{
    using namespace init;
    if (!(REGION_RADIUS > 0.f)) return;
    const auto pos = ::renderer::CAMERA->pos;
    auto distance_squared = [&](const std::array<float, 3> &center) {
        const float dx = pos.x - center[0], dz = pos.z - center[2];
        return dx * dx + dz * dz;
    };
    if (REGION_JOB.valid() &&
        REGION_JOB.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
        try {
            auto prepared = REGION_JOB.get();
            REGION_READER = prepared.reader;
            // Do not install an obsolete region after a large camera jump.
            if (distance_squared(prepared.region.center) >
                    prepared.region.radius * prepared.region.radius * .81f) {
                REGION_STATUS = "Refreshing region after camera movement";
                REQUEST_CENTER = ACTIVE_REGION.center;
                return;
            }
            nanite_scene_info info{};
            model::check(nanite_get_scene_info(prepared.scene->get(), &info));
            const auto begin = std::chrono::steady_clock::now();
            std::unique_ptr<nanite_renderer, decltype(&nanite_destroy)> next(
                nanite_create(prepared.scene->get(), &GPU, &STREAM, &NANITE->config),
                nanite_destroy);
            model::check(bool(next));
            auto preview = create_nanite_preview(next.get());
            STREAM << luisa::compute::synchronize();
            SHADERS[2].unregister(WINDOW);
            SHADERS[2] = std::move(preview);
            auto old = NANITE->renderer;
            NANITE->renderer = next.release();
            nanite_destroy(old);
            NANITE->info = info;
            ::renderer::SCENE_INFO = info;
            ACTIVE_REGION = prepared.region;
            ACTIVE_SOURCE = std::move(prepared.scene);
            REGION_STATUS = "Ready";
            std::fprintf(stderr, "[nanite] region ready: CPU %.1f ms, GPU %.1f ms\n",
                prepared.milliseconds, std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin).count());
        } catch (const std::exception &error) {
            REGION_STATUS = std::string("Region failed: ") + error.what();
            std::fprintf(stderr, "[nanite] %s\n", REGION_STATUS.c_str());
        }
    }
    const float trigger = REGION_RADIUS * .30f;
    // Expand the boot region even while stationary, then prefetch before
    // reaching the edge of the current region.
    const bool grow = ACTIVE_REGION.radius < REGION_RADIUS && REGION_STATUS == "Ready";
    if (!REGION_JOB.valid() &&
        (grow || (distance_squared(ACTIVE_REGION.center) > trigger * trigger &&
                  distance_squared(REQUEST_CENTER) > trigger * trigger * .25f))) {
        request_region({pos.x, pos.y, pos.z}, REGION_RADIUS);
    }
}

int main(int, char **argv)
{
    try
    {
        if (const char *scene = std::getenv("LUISA_SCENE_PATH");
            scene && scene[0] != '\0')
            init::MODEL_PATH = scene;
        uint32_t benchmark_frame_limit = 0u;
        if (const char *frames = std::getenv("NANITE_BENCHMARK_FRAMES");
            frames && frames[0] != '\0')
        {
            char *end = nullptr;
            unsigned long parsed = std::strtoul(frames, &end, 10);
            if (end == frames || *end != '\0' || parsed == 0u ||
                parsed > std::numeric_limits<uint32_t>::max())
                throw std::runtime_error("Invalid NANITE_BENCHMARK_FRAMES value");
            benchmark_frame_limit = static_cast<uint32_t>(parsed);
        }
#if NANITE_DEBUG_TIMING
        const uint32_t benchmark_frames = benchmark_frame_limit;
        struct BenchmarkCameraKeyframe {
            uint32_t frame;
            std::array<float, 5u> pose;
        };
        std::vector<BenchmarkCameraKeyframe> benchmark_camera_path;
        const char *camera_path_file = std::getenv(
            "NANITE_BENCHMARK_CAMERA_PATH");
        const char *single_camera = std::getenv("NANITE_BENCHMARK_CAMERA");
        if (camera_path_file && camera_path_file[0] != '\0' &&
            single_camera && single_camera[0] != '\0')
            throw std::runtime_error(
                "Specify either NANITE_BENCHMARK_CAMERA or "
                "NANITE_BENCHMARK_CAMERA_PATH, not both");
        if (camera_path_file && camera_path_file[0] != '\0') {
            if (!benchmark_frames)
                throw std::runtime_error(
                    "NANITE_BENCHMARK_CAMERA_PATH requires "
                    "NANITE_BENCHMARK_FRAMES");
            std::ifstream path(camera_path_file);
            if (!path)
                throw std::runtime_error(
                    "Could not open NANITE_BENCHMARK_CAMERA_PATH");
            std::string line;
            while (std::getline(path, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                std::array<std::string, 6u> fields;
                std::stringstream row(line);
                bool valid_row = true;
                for (size_t i = 0u; i < fields.size(); ++i) {
                    if (!std::getline(row, fields[i], ',')) {
                        valid_row = false;
                        break;
                    }
                }
                if (benchmark_camera_path.empty() && fields[0] == "frame")
                    continue;
                std::string extra;
                if (!valid_row || std::getline(row, extra, ',')) {
                    throw std::runtime_error(
                        "Camera path rows must contain frame,x,y,z,yaw,pitch");
                }
                char *frame_end = nullptr;
                const unsigned long frame = std::strtoul(
                    fields[0].c_str(), &frame_end, 10);
                if (frame_end == fields[0].c_str() || *frame_end != '\0' ||
                    frame >= benchmark_frames ||
                    frame > std::numeric_limits<uint32_t>::max())
                    throw std::runtime_error(
                        "Camera path frame is outside the benchmark frame range");
                BenchmarkCameraKeyframe keyframe{};
                keyframe.frame = static_cast<uint32_t>(frame);
                for (size_t i = 0u; i < keyframe.pose.size(); ++i) {
                    char *value_end = nullptr;
                    keyframe.pose[i] = std::strtof(
                        fields[i + 1u].c_str(), &value_end);
                    if (value_end == fields[i + 1u].c_str() ||
                        *value_end != '\0' || !std::isfinite(keyframe.pose[i]))
                        throw std::runtime_error(
                            "Camera path contains an invalid pose value");
                }
                if (!benchmark_camera_path.empty() &&
                    keyframe.frame <= benchmark_camera_path.back().frame)
                    throw std::runtime_error(
                        "Camera path frame numbers must increase strictly");
                benchmark_camera_path.push_back(keyframe);
            }
            if (benchmark_camera_path.empty() ||
                benchmark_camera_path.front().frame != 0u)
                throw std::runtime_error(
                    "Camera path must contain a pose at frame 0");
        }
        std::vector<float> benchmark_lod_sweep;
        if (const char *sweep = std::getenv("NANITE_DEBUG_LOD_SWEEP");
            sweep && sweep[0] != '\0')
        {
            const char *cursor = sweep;
            while (*cursor != '\0') {
                char *end = nullptr;
                const float pixels = std::strtof(cursor, &end);
                if (end == cursor || !std::isfinite(pixels) || pixels <= 0.f ||
                    (*end != ',' && *end != '\0'))
                    throw std::runtime_error(
                        "NANITE_DEBUG_LOD_SWEEP must be comma-separated positive values");
                benchmark_lod_sweep.push_back(pixels);
                cursor = *end == ',' ? end + 1 : end;
                if (*cursor == '\0' && *end == ',')
                    throw std::runtime_error(
                        "NANITE_DEBUG_LOD_SWEEP contains an empty value");
            }
            if (!benchmark_frames || benchmark_frames < benchmark_lod_sweep.size() ||
                benchmark_frames % benchmark_lod_sweep.size() != 0u)
                throw std::runtime_error(
                    "NANITE_BENCHMARK_FRAMES must be divisible by the LOD sweep count");
        }
#endif
        luisa::log_level_warning();
#if NANITE_DEBUG_TIMING
        init::enable_gpu_timeline();
#endif
        init::luisa(argv);
        init::imgui();
        model::register_usd_plugins(argv[0]);
        if (!init::renderer(benchmark_frame_limit != 0u)) return 0;

#if NANITE_DEBUG_TIMING
        if (benchmark_frames != 0u) {
            if (single_camera && single_camera[0] != '\0')
            {
                float values[5]{};
                const char *cursor = single_camera;
                for (uint32_t i = 0u; i < 5u; ++i) {
                    char *end = nullptr;
                    values[i] = std::strtof(cursor, &end);
                    if (end == cursor || !std::isfinite(values[i]) ||
                        (i < 4u ? *end != ',' : *end != '\0'))
                        throw std::runtime_error(
                            "NANITE_BENCHMARK_CAMERA must be x,y,z,yaw,pitch");
                    cursor = end + (i < 4u ? 1 : 0);
                }
                renderer::CAMERA->pos = luisa::make_float3(
                    values[0], values[1], values[2]);
                renderer::CAMERA->yaw = values[3];
                renderer::CAMERA->pitch = std::clamp(values[4], -1.55f, 1.55f);
            }
        }
#endif

        init::SHADERS[0] = init::shader(nullptr, [](luisa::compute::ImageFloat image) {
            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f)
            );
        });
#if NANITE_DEBUG_TIMING
        init::timeline_label("FrameClear", init::SHADERS[0].viewport_shader.handle());
#endif

        init::SHADERS[2] = create_nanite_preview(init::NANITE->renderer);
#if NANITE_DEBUG_TIMING
        init::timeline_label("NanitePreview", init::SHADERS[2].viewport_shader.handle());
        init::TIMING_CSV.open("build/nanite-frame-timing.csv", std::ios::out | std::ios::trunc);
        if (!init::TIMING_CSV)
            throw std::runtime_error("Could not create build/nanite-frame-timing.csv");
        init::TIMING_CSV
            << "frame,camera_x,camera_y,camera_z,camera_yaw,camera_pitch,"
               "fps,lod_pixels,frame_total_cpu_ms,prepare_frame_cpu_ms,camera_cpu_ms,"
               "nanite_render_cpu_ms,nanite_chunk_cull_cpu_ms,nanite_instance_lod_cpu_ms,"
               "nanite_command_build_cpu_ms,nanite_command_commit_cpu_ms,"
               "nanite_stream_enqueue_cpu_ms,nanite_stream_submit_cpu_ms,"
               "frame_clear_submit_cpu_ms,imgui_cpu_ms,render_frame_cpu_ms,"
               "page_service_cpu_ms,page_service_event_poll_cpu_ms,"
               "page_service_upload_cpu_ms,page_service_request_cpu_ms,"
               "page_service_decode_cpu_ms,page_service_submit_cpu_ms,"
               "gpu_counters_valid,gpu_counters_frame,"
               "visible_chunks,visible_instances,"
               "visible_direct_instances,visible_assemblies,"
               "early_hzb_culled_assemblies,"
               "visible_chunk_assembly_candidates,gpu_assembly_candidates,"
               "candidate_blocks,candidate_blocks_queued,"
               "early_hzb_culled_candidate_blocks,"
               "candidate_block_queue_overflows,"
               "assembly_candidates_skipped,visible_root_work_bound,"
               "aggregate_chunks_selected,aggregate_proxy_candidates,"
               "aggregate_proxy_rejected,"
               "aggregate_proxy_error_lt_0_5_px,"
               "aggregate_proxy_error_0_5_to_1_px,"
               "aggregate_proxy_error_1_to_2_px,"
               "aggregate_proxy_error_2_to_4_px,"
               "aggregate_proxy_error_4_to_8_px,"
               "aggregate_proxy_error_8_to_16_px,"
               "aggregate_proxy_error_16_to_64_px,"
               "aggregate_proxy_error_ge_64_px,"
               "capacity_fallback_chunks,capacity_fallback_error_pixels_max,"
               "capacity_overflow_predicted,"
               "selected_clusters,"
               "groups_visited,group_cluster_candidates,group_queue_overflows,"
               "root_queue_overflows,"
               "groups_active,groups_refined,groups_lod_stopped,groups_page_wait,"
               "root_groups_visited,groups_terminal,group_error_lt_0_5_px,"
               "group_error_0_5_to_1_px,group_error_1_to_2_px,"
               "group_error_2_to_4_px,group_error_4_to_8_px,"
               "group_error_8_to_16_px,group_error_ge_16_px,"
               "visible_instance_overflow,"
               "selected_triangles,visible_triangles,recovered_triangles,"
               "submitted_vertex_invocations,"
               "initial_visible_clusters,recovered_clusters,"
               "cluster_overflow,requested_pages,page_request_queue_overflows,"
               "assembly_proxy_selected,"
               "assembly_proxy_available_but_rejected,"
               "assembly_proxy_error_lt_0_5_px,"
               "assembly_proxy_error_0_5_to_1_px,"
               "assembly_proxy_error_1_to_2_px,"
               "assembly_proxy_error_2_to_4_px,"
               "assembly_proxy_error_4_to_8_px,"
               "assembly_proxy_error_8_to_16_px,"
               "assembly_proxy_error_16_to_64_px,"
               "assembly_proxy_error_ge_64_px,"
               "indexed_reference_draws,"
               "indexed_reference_triangles\n";
#endif

        uint frame = 0;

        while (!init::WINDOW->should_close() &&
               (!benchmark_frame_limit || frame < benchmark_frame_limit))
        {
#if NANITE_DEBUG_TIMING
            const auto frame_begin = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/begin");
#endif
            init::WINDOW->prepare_frame();
#if NANITE_DEBUG_TIMING
            const auto prepare_done = init::debug_clock::now();
#endif

#if NANITE_DEBUG_TIMING
            if (!benchmark_frames)
#endif
                renderer::CAMERA->update();
#if NANITE_DEBUG_TIMING
            if (benchmark_frames && !benchmark_camera_path.empty()) {
                const auto upper = std::upper_bound(
                    benchmark_camera_path.begin(),
                    benchmark_camera_path.end(), frame,
                    [](uint32_t value, const BenchmarkCameraKeyframe &keyframe) {
                        return value < keyframe.frame;
                    });
                const BenchmarkCameraKeyframe *a;
                const BenchmarkCameraKeyframe *b;
                if (upper == benchmark_camera_path.begin()) {
                    a = b = &benchmark_camera_path.front();
                } else if (upper == benchmark_camera_path.end()) {
                    a = b = &benchmark_camera_path.back();
                } else {
                    a = &*(upper - 1);
                    b = &*upper;
                }
                float t = 0.f;
                if (a != b)
                    t = float(frame - a->frame) /
                        float(b->frame - a->frame);
                auto lerp = [t](float x, float y) {
                    return x + (y - x) * t;
                };
                const float yaw_delta = std::remainder(
                    b->pose[3] - a->pose[3], 6.28318530718f);
                renderer::CAMERA->pos = luisa::make_float3(
                    lerp(a->pose[0], b->pose[0]),
                    lerp(a->pose[1], b->pose[1]),
                    lerp(a->pose[2], b->pose[2]));
                renderer::CAMERA->yaw = a->pose[3] + yaw_delta * t;
                renderer::CAMERA->pitch = std::clamp(
                    lerp(a->pose[4], b->pose[4]), -1.55f, 1.55f);
            }
#endif
            auto view = renderer::CAMERA->view();
#if NANITE_DEBUG_TIMING
            const auto camera_done = init::debug_clock::now();
            if (!benchmark_lod_sweep.empty()) {
                const uint32_t frames_per_lod = benchmark_frames /
                    static_cast<uint32_t>(benchmark_lod_sweep.size());
                const size_t lod_index = std::min<size_t>(
                    frame / frames_per_lod, benchmark_lod_sweep.size() - 1u);
                const float pixels = benchmark_lod_sweep[lod_index];
                init::NANITE->config.lod_pixels = pixels;
                nanite_set_lod_pixels(init::NANITE->renderer, pixels);
            }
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
            service_world_region();
#if NANITE_DEBUG_TIMING
            const auto frame_done = init::debug_clock::now();
            nanite_debug_timings timings{};
            model::check(nanite_get_debug_timings(init::NANITE->renderer, &timings));
            init::TIMING_CSV
                << frame << ','
                << std::fixed << std::setprecision(3)
                << renderer::CAMERA->pos.x << ','
                << renderer::CAMERA->pos.y << ','
                << renderer::CAMERA->pos.z << ','
                << renderer::CAMERA->yaw << ','
                << renderer::CAMERA->pitch << ','
                << ImGui::GetIO().Framerate << ','
                << init::NANITE->config.lod_pixels << ','
                << init::elapsed_ms(frame_begin, frame_done) << ','
                << init::elapsed_ms(frame_begin, prepare_done) << ','
                << init::elapsed_ms(prepare_done, camera_done) << ','
                << timings.cpu_render_api_ms << ','
                << timings.cpu_chunk_cull_ms << ','
                << timings.cpu_instance_lod_ms << ','
                << timings.cpu_command_build_ms << ','
                << timings.cpu_command_commit_ms << ','
                << timings.cpu_stream_enqueue_ms << ','
                << timings.cpu_stream_submit_ms << ','
                << init::elapsed_ms(nanite_done, clear_done) << ','
                << init::elapsed_ms(clear_done, imgui_done) << ','
                << init::elapsed_ms(imgui_done, render_frame_done) << ','
                << timings.cpu_page_service_ms << ','
                << timings.cpu_page_service_event_poll_ms << ','
                << timings.cpu_page_service_upload_ms << ','
                << timings.cpu_page_service_request_ms << ','
                << timings.cpu_page_service_decode_ms << ','
                << timings.cpu_page_service_submit_ms << ','
                << timings.gpu_counters_valid << ','
                << timings.gpu_counters_frame << ','
                << timings.visible_chunks << ','
                << timings.visible_instances << ','
                << timings.visible_direct_instances << ','
                << timings.visible_assemblies << ','
                << timings.early_hzb_culled_assemblies << ','
                << timings.visible_chunk_assembly_candidates << ','
                << timings.gpu_assembly_candidates << ','
                << timings.candidate_blocks << ','
                << timings.candidate_blocks_queued << ','
                << timings.early_hzb_culled_candidate_blocks << ','
                << timings.candidate_block_queue_overflows << ','
                << timings.assembly_candidates_skipped << ','
                << timings.visible_root_work_bound << ','
                << timings.aggregate_chunks_selected << ','
                << timings.aggregate_proxy_candidates << ','
                << timings.aggregate_proxy_rejected << ','
                << timings.aggregate_proxy_error_bins[0] << ','
                << timings.aggregate_proxy_error_bins[1] << ','
                << timings.aggregate_proxy_error_bins[2] << ','
                << timings.aggregate_proxy_error_bins[3] << ','
                << timings.aggregate_proxy_error_bins[4] << ','
                << timings.aggregate_proxy_error_bins[5] << ','
                << timings.aggregate_proxy_error_bins[6] << ','
                << timings.aggregate_proxy_error_bins[7] << ','
                << timings.capacity_fallback_chunks << ','
                << timings.capacity_fallback_error_pixels_max << ','
                << timings.capacity_overflow_predicted << ','
                << timings.selected_clusters << ','
                << timings.groups_visited << ','
                << timings.group_cluster_candidates << ','
                << timings.group_queue_overflows << ','
                << timings.root_queue_overflows << ','
                << timings.groups_active << ','
                << timings.groups_refined << ','
                << timings.groups_lod_stopped << ','
                << timings.groups_page_wait << ','
                << timings.root_groups_visited << ','
                << timings.groups_terminal << ','
                << timings.group_lod_error_bins[0] << ','
                << timings.group_lod_error_bins[1] << ','
                << timings.group_lod_error_bins[2] << ','
                << timings.group_lod_error_bins[3] << ','
                << timings.group_lod_error_bins[4] << ','
                << timings.group_lod_error_bins[5] << ','
                << timings.group_lod_error_bins[6] << ','
                << timings.visible_instance_overflow << ','
                << timings.selected_triangles << ','
                << timings.visible_triangles << ','
                << timings.recovered_triangles << ','
                << timings.submitted_vertex_invocations << ','
                << timings.initial_visible_clusters << ','
                << timings.recovered_clusters << ','
                << timings.cluster_overflow << ','
                << timings.requested_pages << ','
                << timings.page_request_queue_overflows << ','
                << timings.assembly_proxy_selected << ','
                << timings.assembly_proxy_available_but_rejected << ','
                << timings.assembly_proxy_error_bins[0] << ','
                << timings.assembly_proxy_error_bins[1] << ','
                << timings.assembly_proxy_error_bins[2] << ','
                << timings.assembly_proxy_error_bins[3] << ','
                << timings.assembly_proxy_error_bins[4] << ','
                << timings.assembly_proxy_error_bins[5] << ','
                << timings.assembly_proxy_error_bins[6] << ','
                << timings.assembly_proxy_error_bins[7] << ','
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

        // Release the worker before destroying application resources.
        if (init::REGION_JOB.valid()) init::REGION_JOB.wait();
        init::SHADERS[2] = Shader{};
        nanite_destroy(init::NANITE->renderer);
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
