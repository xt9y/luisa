#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include "sources/world_chunks.h"
#include <optional>
#include <atomic>
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include "sources/loading_progress.h"
#include "sources/cook_process.h"
#include "sources/regional_chunks.h"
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
#include <mutex>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono>
#include <future>
#include <functional>
#include <map>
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
    uint64_t viewport_texture{};
    luisa::compute::Shader2D<luisa::compute::Image<float>> viewport_shader;
    std::function<void(luisa::compute::Stream &,const luisa::compute::Image<float> &)> bound_dispatch;
    uint64_t bound_handle{};

    void submit(luisa::compute::Stream &stream) const
    {
        if(bound_dispatch)bound_dispatch(stream,viewport_image);
        else stream << viewport_shader(viewport_image).dispatch(viewport_image.size());
    }
    uint64_t handle() const {
        return bound_dispatch?bound_handle:viewport_shader.handle();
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
    nanite_renderer *active_renderer() const noexcept {
        return renderer&&renderer->generation?renderer:nullptr;
    }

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
    using ChunkWindow = world_chunks::Window;
    using PreparedRenderer = std::unique_ptr<nanite_renderer, decltype(&nanite_destroy)>;
    struct RetiredRegion {
        PreparedRenderer renderer{nullptr,nanite_destroy};
        Shader preview{};
        luisa::compute::Event event;
        uint64_t fence{};
    };
    std::optional<RetiredRegion> RETIRED_REGION;
    struct PreparedRegion {
        ChunkWindow window;
        std::array<float, 3> spawn;
        std::shared_ptr<openusd::RegionalReader> reader;
        std::shared_ptr<model::Scene> scene;
        double milliseconds{};
        std::optional<openusd::PlacementBounds> world_bounds;
        bool full_world = false;
        double gpu_milliseconds{};
        PreparedRenderer renderer{nullptr, nanite_destroy};
    };
    bool CHUNK_MODE = true;
    bool FULL_WORLD_MODE = false;
    bool FULL_WORLD_STARTUP = false;
    bool WORLD_LOADED = false;
    bool ARCHIVE_MODE = false;
    bool BASIC_REGION_READY = false;
    bool BASIC_COMPLETE_ARCHIVE = false;
    uint64_t BASIC_LAST_TRANSITION_GPU_BYTES{},BASIC_PEAK_TRANSITION_GPU_BYTES{};
    std::string ARCHIVE_PATH;
    float CHUNK_SIZE = 8.f;
    uint32_t CHUNK_RADIUS = 2u; // base render radius, in chunks
    world_archive::BasicAxes RENDER_AXES{2u,2u,2u};
    std::array<float,3> RENDER_CENTER{};
    bool CHUNKS_FROZEN=false,SHOW_RENDER_CHUNKS=false,SHOW_STREAM_CHUNKS=false;
    bool CHUNK_RADIUS_EDITING=false;
    bool SHOW_CHUNK_BORDERS = false;
    static ChunkWindow stream_window(const std::array<float,3> &position) {
        world_archive::BasicAxes axes{RENDER_AXES[0]+1u,RENDER_AXES[1]+1u,RENDER_AXES[2]+1u};
        return {world_chunks::cell_at(position[0],position[1],position[2],CHUNK_SIZE),
            std::max({axes[0],axes[1],axes[2]}),axes};
    }
    static bool render_cell_intersects(const std::array<int64_t,3> &cell) {
        double q=0.;
        for(unsigned k=0;k<3;++k) {
            const double lo=double(cell[k])*CHUNK_SIZE,hi=lo+CHUNK_SIZE;
            const double d=std::max({lo-RENDER_CENTER[k],double(RENDER_CENTER[k])-hi,0.});
            const double n=d/(double(RENDER_AXES[k])*CHUNK_SIZE);
            q+=n*n;
        }
        return q<=1.;
    }
    std::optional<openusd::PlacementBounds> WORLD_BOUNDS;
    ChunkWindow ACTIVE_WINDOW{}, REQUEST_WINDOW{};
    std::optional<ChunkWindow> FAILED_WINDOW;
    std::shared_ptr<openusd::RegionalReader> REGION_READER;
    std::shared_ptr<model::Scene> ACTIVE_SOURCE;
    std::future<PreparedRegion> REGION_JOB;
    std::shared_ptr<std::atomic_bool> REGION_CANCEL;
    std::string REGION_STATUS;
    std::shared_ptr<loading::Progress> LOAD_PROGRESS;
    std::string USD_EXECUTABLE;
    std::once_flag USD_PLUGINS;
    static void draw_loading_progress(double x, double z) {
        if (!LOAD_PROGRESS) return;
        // Refresh the potentially large occupancy map at 5 Hz, not every frame.
        static loading::Snapshot snapshot;
        static std::weak_ptr<loading::Progress> previous;
        static auto last = loading::Clock::time_point{};
        const auto now = loading::Clock::now();
        if (previous.lock() != LOAD_PROGRESS || now - last >= std::chrono::milliseconds(200)) {
            snapshot = LOAD_PROGRESS->snapshot();
            previous = LOAD_PROGRESS;
            last = now;
        }
        const double elapsed = LOAD_PROGRESS->elapsed();
        static auto heartbeat = loading::Clock::time_point{};
        if (!snapshot.published && !snapshot.failed && now - heartbeat >= std::chrono::seconds(5)) {
            std::fprintf(stderr, "[load] heartbeat: %s; %llu/%llu; %.1f s; memory %.1f MiB\n",
                snapshot.phase.c_str(), (unsigned long long)snapshot.done, (unsigned long long)snapshot.total,
                elapsed, loading::memory_mib());
            heartbeat = now;
        }
        loading::draw(snapshot, elapsed, CHUNK_SIZE, x, z);
    }
    static void publish_loading_progress() {
        if (!LOAD_PROGRESS || !ACTIVE_SOURCE) return;
        // The archive already has every spatial cell indexed. Avoid walking
        // and copying the full world map on the interactive publication path.
        if (ARCHIVE_MODE) { LOAD_PROGRESS->publish({}); return; }
        std::vector<loading::Cell> occupied;
        const auto &cells = ACTIVE_SOURCE->get()->data->spatial_chunks;
        occupied.reserve(cells.size());
        for (const auto &[cell, id] : cells) { (void)id; occupied.emplace_back(cell[0], cell[2]); }
        LOAD_PROGRESS->publish(occupied);
    }
    bool EXPLICIT_SPAWN = false;
    bool FRAME_RENDERED = true;
    bool PREVIEW_READY = false;
    bool FIRST_GEOMETRY_PRESENTED = false;
    std::array<float, 3> REQUEST_SPAWN{};
    const auto START_TIME = std::chrono::steady_clock::now();
    static double startup_ms() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - START_TIME).count();
    }
    std::string RENDER_FAILURE;

    static openusd::Region region_for(ChunkWindow window, float size)
    {
        const auto center = world_chunks::center(window.cell, size);
        return {{center[0], 0., center[1]},
            world_chunks::half_width(window, size), true};
    }

    static std::optional<uint64_t> world_radius(world_chunks::Cell center)
    {
        if (!WORLD_BOUNDS || !WORLD_BOUNDS->valid) return {};
        try {
            const auto &b = *WORLD_BOUNDS;
            const auto lo = world_chunks::cell_at(b.min_x, b.min_z, CHUNK_SIZE);
            const auto hi = world_chunks::cell_at(b.max_x, b.max_z, CHUNK_SIZE);
            return std::max(world_chunks::ring(center, lo), world_chunks::ring(center, hi));
        } catch (const std::runtime_error &) { return {}; }
    }

    static uint32_t ring_limit(world_chunks::Cell center)
    {
        (void)center;
        return CHUNK_RADIUS;
    }

    static bool world_fully_covered(ChunkWindow window)
    {
        const auto needed = world_radius(window.cell);
        return needed && *needed <= window.radius;
    }

    static ChunkWindow next_chunk_window(world_chunks::Cell player)
    {
        if (world_fully_covered(ACTIVE_WINDOW)) return ACTIVE_WINDOW;
        // One invisible halo ring absorbs ordinary cell crossings while
        // the next entering strip is being prepared.
        return world_chunks::next_bounded_window(ACTIVE_WINDOW, player, CHUNK_RADIUS + 1u);
    }

    // Storage, loading and rendering use exactly the same 3D cells.
    static float archive_cell_size(float player_chunk_size) {
        return player_chunk_size;
    }

    static void cook_world_archive(const std::string &source, const std::string &destination,
                                   float size, const std::function<void()> &checkpoint = {},
                                   const std::shared_ptr<loading::Progress> &progress = {}) {
        const auto begin = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[archive] cooking %s -> %s (one-time asset preparation)\n",
            source.c_str(), destination.c_str());
        std::call_once(USD_PLUGINS, [] {
            model::register_usd_plugins(USD_EXECUTABLE.c_str());
        });
        if (checkpoint) checkpoint();
        auto reader = std::make_shared<openusd::RegionalReader>(source.c_str());
        model::Scene scene(reader, openusd::Region{}, nullptr, checkpoint, archive_cell_size(size));
        scene.set_archive_cook(destination);
        openusd::ImportObserver observer;
        observer.progress = [progress](const char *phase, uint64_t done, uint64_t total,
                                       uint64_t detail, uint64_t detail_total) {
            if (progress) progress->report(phase, done, total, detail, detail_total);
        };
        scene.set_loading_observer(std::move(observer),
            [progress, checkpoint](const char *phase, uint64_t done, uint64_t total) {
                if (checkpoint) checkpoint();
                if (progress) progress->report(phase, done, total);
            });
        scene.prepare();
        if (scene.empty()) throw std::runtime_error("Cannot build archive from an empty world");
        scene.release_import_reader();
        reader->release_stage();
        if (checkpoint) checkpoint();
        if (progress) progress->report("Writing compiled world archive");
        world_archive::write_basic(destination, *scene.get(), checkpoint);
        std::fprintf(stderr, "[archive] wrote %s in %.1f ms\n", destination.c_str(),
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count());
    }

    static void request_region(ChunkWindow window, std::array<float, 3> spawn = {},
                               bool full_world = false)
    {
        if (REGION_JOB.valid()) return;
        REQUEST_WINDOW = window;
        REQUEST_SPAWN = spawn;
        const bool infer_spawn = !full_world && !EXPLICIT_SPAWN && !ACTIVE_SOURCE &&
            !REGION_READER && CHUNK_MODE;
        REGION_STATUS = ARCHIVE_MODE ? "Loading local chunk cache" :
            (full_world ? "Importing complete world (CPU + GPU setup)" : "Loading entering chunks");
        const std::string path = MODEL_PATH;
        const std::string archive_path = ARCHIVE_MODE ? ARCHIVE_PATH : std::string{};
        const bool chunk_mode = CHUNK_MODE;
        const float size = CHUNK_SIZE;
        const auto config = NANITE->config;
        const char *background_gpu = std::getenv("NANITE_BACKGROUND_GPU");
        const bool async_gpu = !background_gpu || std::strcmp(background_gpu, "0") != 0;
        REGION_CANCEL = std::make_shared<std::atomic_bool>(false);
        auto old_progress = LOAD_PROGRESS ? LOAD_PROGRESS->snapshot() : loading::Snapshot{};
        LOAD_PROGRESS = std::make_shared<loading::Progress>(size, &old_progress);
        LOAD_PROGRESS->report(ARCHIVE_MODE ? "Checking local chunk cache" :
            (full_world ? "Starting full-world import" : "Starting regional import"));
        REGION_JOB = std::async(std::launch::async,
            [window, spawn, path, archive_path, infer_spawn, chunk_mode, size, full_world, config, async_gpu,
             reader = REGION_READER, previous = ACTIVE_SOURCE,
             previous_gpu = ARCHIVE_MODE?NANITE->active_renderer():nullptr,
             world_bounds = WORLD_BOUNDS, cancelled = REGION_CANCEL, progress = LOAD_PROGRESS]() mutable {
                const uint64_t process_budget=archive_path.empty()?0u:
                    nanite_detail::basic_budget_bytes("NANITE_BASIC_PROCESS_BUDGET_MIB");
                // The checkpoint may outlive this worker through the
                // imported scene. Retain its throttle state by value.
                auto last_memory_check=std::make_shared<std::atomic<int64_t>>(-1000);
                auto checkpoint = [cancelled,process_budget,last_memory_check] {
                    if (cancelled->load(std::memory_order_relaxed))
                        throw world_chunks::Cancelled{};
                    if(!process_budget)return;
                    const auto now=std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                    int64_t last=last_memory_check->load(std::memory_order_relaxed);
                    if(now-last>=100&&last_memory_check->compare_exchange_strong(last,now,std::memory_order_relaxed)) {
                        const double footprint=loading::memory_mib();
                        if(footprint>0.&&footprint*1048576.>=double(process_budget))
                            throw std::runtime_error("Regional load exceeded NANITE_BASIC_PROCESS_BUDGET_MIB");
                    }
                };
                const auto begin = std::chrono::steady_clock::now();
                if(!archive_path.empty())
                    std::fprintf(stderr,"[chunks] request center=(%lld,%lld,%lld) radius=%u\n",
                        (long long)window.cell.x,(long long)window.cell.y,(long long)window.cell.z,window.radius);
                if (archive_path.empty()) {
                    progress->report("Registering USD plugins");
                    std::call_once(USD_PLUGINS, [] {
                        model::register_usd_plugins(USD_EXECUTABLE.c_str());
                    });
                    checkpoint();
                }
                auto attach_progress = [&](const std::shared_ptr<model::Scene> &scene) {
                    openusd::ImportObserver observer;
                    observer.progress = [progress, full_world](const char *phase, uint64_t done, uint64_t total, uint64_t detail, uint64_t detail_total) {
                        if (full_world && std::strcmp(phase, "Source import complete") == 0) progress->finish_discovery();
                        progress->report(phase, done, total, detail, detail_total);
                    };
                    observer.placement = [progress](double x, double z, unsigned event) {
                        progress->placement(x, z, event);
                    };
                    scene->set_loading_observer(std::move(observer), [progress, checkpoint](const char *phase, uint64_t done, uint64_t total) {
                        if (std::strcmp(phase,"Compiling bounded spatial proxies")==0) checkpoint();
                        progress->report(phase, done, total);
                    });
                };
                std::shared_ptr<model::Scene> scene;
                if (!archive_path.empty()) {
                    const regional_chunks::Cell center{window.cell.x,window.cell.y,window.cell.z};
                    // A prepared whole-world archive is a sparse directory
                    // of occupied cells. Never enumerate millions of empty
                    // cells at large radii, and never open USD in this path.
                    auto complete=previous?previous->archive_source():nullptr;
                    if(!complete&&world_archive::current(archive_path,path,size))
                        complete=world_archive::open_basic(archive_path);
                    if(complete) {
                        progress->report("Querying sparse cooked world");
                        std::span<const world_archive::BasicCell> old_cells;
                        const bool same_archive=previous&&previous->archive_source()==complete;
                        if(same_archive)old_cells=previous->get()->data->basic_occupied_cells;
                        const auto delta=world_archive::select_cells(*complete,center,window.radius,window.axes,old_cells,checkpoint);
                        std::fprintf(stderr,"[chunks] cell delta: +%zu -%zu retained=%zu\n",
                            delta.entering.size(),delta.leaving.size(),delta.retained);
                        const auto hlod=world_hlod::select(archive_path,*complete,delta.active,center,window.radius,window.axes,checkpoint);
                        if(same_archive&&delta.entering.empty()&&delta.leaving.empty()&&
                            previous->get()->data->basic_hlod_cells==hlod.cells&&
                            previous->get()->data->basic_hlod_archives==hlod.archives) {
                            // The continuous render ellipsoid is a camera
                            // parameter. No geometry or GPU resource changes
                            // are necessary if the occupied cells agree.
                            scene=previous;
                        } else {
                            std::vector<world_archive::BasicSelection> selection{{complete,{},false}};
                            selection.front().cells.insert(delta.active.begin(),delta.active.end());
                            if(!hlod.levels.empty()) {
                                selection.front().suppressed=hlod.suppressed;
                                for(const auto &level:hlod.levels)
                                    selection.push_back({level.proxy,std::set<world_archive::BasicCell>(level.cells.begin(),level.cells.end()),false,true,{}});
                            }
                            auto snapshot=world_archive::extract_basic(selection,center,window.radius,size,config,checkpoint,window.axes);
                            scene=std::make_shared<model::Scene>(complete,
                                std::move(snapshot.scene),snapshot.placements,snapshot.cells);
                        }
                    } else {
                    if(window.radius>17u)
                        throw std::runtime_error("Large radii require the explicitly prepared sparse world archive");
                    const auto dir=regional_chunks::directory(archive_path,size);
                    const auto wanted=regional_chunks::sphere(center,window.radius,window.axes);
                    const auto missing=regional_chunks::missing(dir,wanted,path,size);
                    if(!missing.empty()) {
                        if(!std::filesystem::is_regular_file(path))
                            throw std::runtime_error("Missing chunk cache entries and source USD is unavailable");
                        const auto phase="Cooking "+std::to_string(missing.size())+" local chunks (cache misses only)";
                        progress->report(phase.c_str());
                        // Reuse the USD stage and its placement index across
                        // cache misses. Cached-only startups never open USD.
                        const char *isolated=std::getenv("NANITE_ISOLATED_COOK");
                        if(isolated&&std::strcmp(isolated,"1")==0&&!window.axes[0]) {
                            cook_process::run(USD_EXECUTABLE,path,archive_path,size,checkpoint,
                                {std::to_string(center[0]),std::to_string(center[1]),
                                 std::to_string(center[2]),std::to_string(window.radius)});
                        } else {
                            std::call_once(USD_PLUGINS,[] {model::register_usd_plugins(USD_EXECUTABLE.c_str());});
                            if(!reader)reader=std::make_shared<openusd::RegionalReader>(path.c_str());
                            openusd::ImportObserver observer;
                            observer.progress=[progress](const char *p,uint64_t d,uint64_t t,uint64_t dd,uint64_t dt){
                                progress->report(p,d,t,dd,dt);
                            };
                            observer.placement=[progress](double x,double z,unsigned event){progress->placement(x,z,event);};
                            regional_chunks::cook(path,archive_path,size,center,window.radius,checkpoint,observer,reader.get(),window.axes);
                        }
                    }
                    checkpoint();
                    progress->report("Loading full-detail chunk sphere from cache");
                    auto snapshot=regional_chunks::load(path,archive_path,size,center,window.radius,config,checkpoint,window.axes);
                    scene=std::make_shared<model::Scene>(nullptr,
                        std::move(snapshot.scene),snapshot.placements,snapshot.cells);
                    }
                } else if (chunk_mode) {
                    if (!reader) {
                        progress->report("Opening USD stage");
                        const auto open_begin = std::chrono::steady_clock::now();
                        reader = std::make_shared<openusd::RegionalReader>(path.c_str());
                        std::fprintf(stderr, "[load] USD stage open %.1f ms\n",
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - open_begin).count());
                    }
                    scene = std::make_shared<model::Scene>(reader,
                        full_world ? openusd::Region{} : region_for(window, size),
                        previous, checkpoint, size);
                } else {
                    scene = std::make_shared<model::Scene>(path);
                }
                if (archive_path.empty()) {
                    attach_progress(scene);
                    scene->prepare();
                }
                if (infer_spawn && scene->empty()) {
                    checkpoint();
                    progress->report("Finding spawn in authored scene");
                    spawn = reader->suggest_start();
                    checkpoint();
                    window.cell = world_chunks::cell_at(spawn[0], spawn[2], size);
                    scene = std::make_shared<model::Scene>(reader, region_for(window, size),
                        nullptr, checkpoint, size);
                    attach_progress(scene);
                    scene->prepare();
                }
                checkpoint();
                // Do not block first presentation on a full-scene bound query.
                // A regional request must not compute full-world bounds.
                // The bounded working set is independent of total scene size.
                checkpoint();
                const double cpu_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin).count();
                PreparedRegion result{window, spawn, std::move(reader), std::move(scene),
                    cpu_ms, world_bounds, full_world};
                if (full_world && archive_path.empty()) {
                    // The compiled Nanite scene owns its geometry. USD stage
                    // payloads and index arrays can be released before GPU allocation.
                    result.scene->release_import_reader();
                    if (result.reader) result.reader->release_stage();
                }
                // The bootstrap renderer remains active on STREAM. The final
                // world has its own initialization stream and is not published
                // until all resource uploads have completed.
                if (chunk_mode && async_gpu && !result.scene->empty() && result.scene!=previous &&
                    (!previous || result.scene->added() != 0u ||
                     result.scene->retained() != previous->retained() + previous->added())) {
                    std::fprintf(stderr, "[world] %s CPU import %.1f ms; %zu placements; preparing GPU resources\n",
                        full_world ? "full" : "bootstrap", cpu_ms, result.scene->retained() + result.scene->added());
                    progress->report("Initializing GPU resources");
                    const auto gpu_begin = std::chrono::steady_clock::now();
                    try {
                        auto upload_stream = GPU.create_stream(luisa::compute::StreamTag::GRAPHICS);
                        result.renderer.reset(nanite_create_reusing(result.scene->get(), &GPU,
                            &STREAM, &upload_stream, &config, previous_gpu));
                        model::check(bool(result.renderer));
                    } catch (const std::exception &error) {
                        // Never silently block the interactive archive path.
                        if (!archive_path.empty()) throw;
                        // Do not discard the completed CPU import if an older
                        // backend cannot initialize resources on another stream.
                        std::fprintf(stderr, "[world] background GPU initialization failed: %s; retaining prepared CPU scene for render-thread setup\n",
                            error.what());
                    }
                    result.gpu_milliseconds = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - gpu_begin).count();
                }
                checkpoint();
                if(process_budget&&loading::memory_mib()*1048576.>=double(process_budget))
                    throw std::runtime_error("Prepared region exceeded NANITE_BASIC_PROCESS_BUDGET_MIB");
                progress->report("Waiting to publish scene", 1u, 1u);
                return result;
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
        shader.submit(init::STREAM);
    }

    static void setup_camera() 
    {
        renderer::CAMERA = new Camera(renderer::SCENE_INFO);
    }

    // World-space grid projected over the Nanite viewport.
    static void draw_chunk_borders(ImVec2 origin, ImVec2 extent)
    {
        if (!init::CHUNK_MODE || !init::SHOW_CHUNK_BORDERS || !CAMERA ||
            extent.x <= 0.f || extent.y <= 0.f) return;
        const auto view = CAMERA->view();
        const auto eye = CAMERA->pos, f = CAMERA->forward(), r = CAMERA->right();
        const auto u = cross3(r, f);
        const auto player = world_chunks::cell_at(eye.x, eye.z, init::CHUNK_SIZE);
        const float sy = view.tan_half_fov_y;
        const float sx = sy * float(init::NANITE->config.width) / float(init::NANITE->config.height);
        const float near_z = std::max(.05f, view.near_plane);
        const float size = init::CHUNK_SIZE;
        const float low = std::floor(eye.y / size) * size - size;
        const float high = low + 3.f * size;
        auto *draw = ImGui::GetWindowDrawList();
        draw->PushClipRect(origin, ImVec2(origin.x + extent.x, origin.y + extent.y), true);
        auto line = [&](luisa::float3 a, luisa::float3 b, ImU32 color, float thickness) {
            a = a - eye; b = b - eye;
            float za = dot3(a, f), zb = dot3(b, f);
            if (za < near_z && zb < near_z) return;
            if (za < near_z) { a = a + (b - a) * ((near_z - za) / (zb - za)); za = near_z; }
            if (zb < near_z) { b = b + (a - b) * ((near_z - zb) / (za - zb)); zb = near_z; }
            auto project = [&](luisa::float3 v, float z) {
                const float x = dot3(v, r) / (z * sx);
                const float y = dot3(v, u) / (z * sy);
                return ImVec2(origin.x + extent.x * (.5f + .5f * x),
                              origin.y + extent.y * (.5f - .5f * y));
            };
            draw->AddLine(project(a, za), project(b, zb), color, thickness);
        };
        const int radius = int(std::min(8u, std::max(2u, init::CHUNK_RADIUS)));
        for (int layer = radius; layer >= 0; --layer)
        for (int dz = -layer; dz <= layer; ++dz) for (int dx = -layer; dx <= layer; ++dx) {
            if (std::max(std::abs(dx), std::abs(dz)) != layer) continue;
            const world_chunks::Cell cell{player.x + dx, player.z + dz};
            const auto ring = world_chunks::ring(cell, player);
            const bool resident = init::WORLD_LOADED || (init::ACTIVE_SOURCE && init::ACTIVE_WINDOW.contains(cell));
            const ImU32 color = !resident ? IM_COL32(240,70,65,155) :
                ring == 0 ? IM_COL32(255,215,35,255) :
                ring == 1 ? IM_COL32(65,235,110,220) :
                ring == 2 ? IM_COL32(75,170,255,190) : IM_COL32(125,155,185,90);
            const float x = float(cell.x) * size, z = float(cell.z) * size;
            const float thickness = ring == 0 ? 2.f : 1.f;
            const std::array<luisa::float3,4> p = {
                luisa::make_float3(x, low, z), luisa::make_float3(x + size, low, z),
                luisa::make_float3(x + size, low, z + size), luisa::make_float3(x, low, z + size)};
            for (unsigned i = 0; i < 4; ++i) {
                auto a = p[i], b = p[(i+1u)%4u];
                line(a,b,color,thickness);
                auto top = a; top.y = high;
                line(a,top,color,thickness);
                b.y = high;
                line(top,b,color,thickness);
            }
        }
        draw->PopClipRect();
    }

    #include "sources/chunk_debug.inl"

    static void imgui()
    {
        for (Shader shader : init::SHADERS) {
            if (shader.name != nullptr) {
                if (ImGui::Begin(shader.name))
                {
                    if (init::FRAME_RENDERED) {
                        shader.submit(init::STREAM);
                        if (shader.viewport_texture == init::SHADERS[2].viewport_texture)
                            init::PREVIEW_READY = true;
                    } else if (!init::PREVIEW_READY) {
                        init::STREAM << init::SHADERS[0].viewport_shader(shader.viewport_image)
                            .dispatch(shader.viewport_image.size());
                    }
                    const auto origin = ImGui::GetCursorScreenPos();
                    const auto extent = ImGui::GetContentRegionAvail();
                    ImGui::Image(static_cast<ImTextureID>(shader.viewport_texture), extent);
                    if (shader.viewport_texture == init::SHADERS[2].viewport_texture)
                        draw_chunk_borders(origin, extent);
                } ImGui::End();
            }
        }

        ImGui::Begin("debug");
        ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
        if (CAMERA) {
            const auto p = CAMERA->pos;
            const auto d = CAMERA->forward();
            constexpr float deg = 57.29577951308232f;
            ImGui::Text("Position XYZ: %.3f, %.3f, %.3f", p.x, p.y, p.z);
            ImGui::Text("Yaw / pitch: %.3f, %.3f deg",
                CAMERA->yaw * deg, CAMERA->pitch * deg);
            ImGui::TextDisabled("Forward: %.4f, %.4f, %.4f", d.x, d.y, d.z);
            if (ImGui::Button("Copy camera pose")) {
                char pose[256];
                std::snprintf(pose, sizeof(pose),
                    "NANITE_START_POSITION=%.6f,%.6f,%.6f NANITE_START_ROTATION=%.6f,%.6f",
                    p.x, p.y, p.z, CAMERA->yaw * deg, CAMERA->pitch * deg);
                ImGui::SetClipboardText(pose);
            }
        }
        ImGui::Text("Loader: %s", init::ARCHIVE_MODE ? "Full-detail 3D chunks" : "Legacy USD");
        if (init::ARCHIVE_MODE) {
            const auto cell=world_chunks::cell_at(CAMERA->pos.x,CAMERA->pos.y,CAMERA->pos.z,init::CHUNK_SIZE);
            ImGui::Text("Player chunk: %lld, %lld, %lld",(long long)cell.x,(long long)cell.y,(long long)cell.z);
            ImGui::Text("Chunk: %.0f x %.0f x %.0f m",init::CHUNK_SIZE,init::CHUNK_SIZE,init::CHUNK_SIZE);
            const bool loading=init::REGION_JOB.valid();
            if(ImGui::Button(init::CHUNKS_FROZEN?"Resume chunk updates":"Freeze chunk updates")) {
                init::CHUNKS_FROZEN=!init::CHUNKS_FROZEN;
                if(init::CHUNKS_FROZEN&&init::REGION_CANCEL)
                    init::REGION_CANCEL->store(true,std::memory_order_relaxed);
                if(!init::CHUNKS_FROZEN)init::FAILED_WINDOW.reset();
            }
            ImGui::SameLine();
            ImGui::TextDisabled("%s",init::CHUNKS_FROZEN?"Frozen":"Following camera");
            const int limit=init::BASIC_COMPLETE_ARCHIVE?512:16;
            ImGui::BeginDisabled(init::CHUNKS_FROZEN);
            init::CHUNK_RADIUS_EDITING=false;
            int base=int(init::CHUNK_RADIUS);
            if(ImGui::SliderInt("Render radius (chunks)",&base,1,limit)) {
                init::CHUNK_RADIUS=uint32_t(base);
                init::RENDER_AXES.fill(uint32_t(base));
            }
            init::CHUNK_RADIUS_EDITING|=ImGui::IsItemActive();
            const char *axis_labels[]={"Radius X (chunks)","Radius Y (chunks)","Radius Z (chunks)"};
            for(unsigned k=0;k<3;++k) {
                int value=int(init::RENDER_AXES[k]);
                if(ImGui::SliderInt(axis_labels[k],&value,1,limit))init::RENDER_AXES[k]=uint32_t(value);
                init::CHUNK_RADIUS_EDITING|=ImGui::IsItemActive();
            }
            if(ImGui::Button("Reset to sphere"))init::RENDER_AXES.fill(init::CHUNK_RADIUS);
            ImGui::EndDisabled();
            ImGui::Text("Render XYZ: %u / %u / %u chunks",init::RENDER_AXES[0],init::RENDER_AXES[1],init::RENDER_AXES[2]);
            ImGui::Text("Stream XYZ: %u / %u / %u chunks (+1)",init::RENDER_AXES[0]+1,init::RENDER_AXES[1]+1,init::RENDER_AXES[2]+1);
            if(loading)ImGui::TextWrapped("Streaming replacement; resident geometry remains available.");
            ImGui::Checkbox("Render volume debug",&init::SHOW_RENDER_CHUNKS);
            ImGui::Checkbox("Streamed chunks debug",&init::SHOW_STREAM_CHUNKS);
            ImGui::Text("State: %s",init::REGION_STATUS.c_str());
            if(ImGui::SliderFloat("Projected error (px)",&init::NANITE->config.lod_pixels,.25f,4.f,"%.2f"))
                if(init::NANITE->active_renderer())nanite_set_lod_pixels(init::NANITE->active_renderer(),init::NANITE->config.lod_pixels);
            if(init::BASIC_REGION_READY&&init::ACTIVE_SOURCE) {
                ImGui::Text("Resident occupied cells: %zu",init::ACTIVE_SOURCE->loaded_cells());
                ImGui::Text("Original triangles: %zu",init::NANITE->info.source_triangles);
            }
            if(init::NANITE->active_renderer()) {
                const auto &pages=init::NANITE->active_renderer()->generation->pages;
                ImGui::Text("Resident pages: %zu / %zu",pages.resident_pages.size(),pages.scene.pages.size());
                if(pages.virtual_lease) {
                    const auto &arena=*pages.virtual_lease->arena;
                    uint used=0u,capacity=0u,reserve=0u;
                    size_t allocations=0u,roots=0u;
                    {
                        std::lock_guard lock(arena.mutex);
                        capacity=arena.capacity;
                        used=capacity-arena.available;
                        reserve=arena.transition_reserve;
                        allocations=arena.live.size();
                        roots=arena.ready_roots.size();
                    }
                    constexpr double mib=sizeof(luisa::uint4)/1048576.;
                    char memory[128];
                    std::snprintf(memory,sizeof(memory),"%.1f / %.1f MiB allocated",
                        double(used)*mib,double(capacity)*mib);
                    ImGui::TextUnformatted("Shared packed geometry arena");
                    ImGui::ProgressBar(capacity?float(used)/float(capacity):0.f,
                        ImVec2(-1.f,0.f),memory);
                    ImGui::Text("Transition reserve: %.1f MiB | free: %.1f MiB",
                        double(reserve)*mib,double(capacity-used)*mib);
                    ImGui::Text("Unique allocations: %zu | cached roots: %zu",allocations,roots);
                    ImGui::Text("Retiring page ranges: %zu",pages.virtual_lease->retired.size());
                    const uint root_pressure=arena.root_pressure();
                    if(root_pressure)ImGui::Text("Incoming root allocation: %.2f MiB",double(root_pressure)*mib);
                    ImGui::Text("Transition evictions: %llu",(unsigned long long)pages.transition_evictions);
                }
                if(pages.scene.basic_virtual_pages) {
                    ImGui::Text("Page requests: %u | dropped: %u",pages.request_count_readback,pages.request_overflow_readback);
                    ImGui::Text("Admitted: %llu | fence retries: %llu | stale: %llu",
                        (unsigned long long)pages.decoded_admitted_pages,
                        (unsigned long long)pages.decoded_retry_pages,(unsigned long long)pages.decoded_stale_pages);
                    ImGui::Text("Queued: %zu | deferred decoded: %zu",
                        pages.pending_page_requests.size(),pages.deferred_decoded.pages.size());
                    if(!pages.basic_prefetch_source.empty())
                        ImGui::Text("Predictive page requests: %llu",(unsigned long long)pages.basic_prefetch_requests);
                    if(!pages.basic_dependencies.nodes.empty())
                        ImGui::Text("Dependency promotions: %llu",(unsigned long long)pages.basic_dependency_promotions);
                }
                const auto &vis=init::NANITE->active_renderer()->generation->vis;
                using MemoryClass=nanite_detail::BasicGpuInventory::Class;
                constexpr double gpu_mib=1./1048576.;
                const auto &inventory=vis.inventory;
                auto memory=[&](MemoryClass category){return double(inventory.totals[size_t(category)])*gpu_mib;};
                ImGui::Text("Nominal GPU: %.1f MiB | transition peak: %.1f MiB",
                    double(inventory.total)*gpu_mib,double(init::BASIC_PEAK_TRANSITION_GPU_BYTES)*gpu_mib);
                ImGui::Text("Geometry %.1f | streaming %.1f | instances %.1f MiB",
                    memory(MemoryClass::geometry),memory(MemoryClass::streaming),memory(MemoryClass::instances));
                ImGui::Text("Frame %.1f | metadata %.1f | scratch %.1f MiB",
                    memory(MemoryClass::frame),memory(MemoryClass::metadata),memory(MemoryClass::scratch));
                ImGui::TextDisabled("Excludes driver, preview, CPU, in-flight staging and indirect storage.");
                if(const auto budget=nanite_detail::basic_gpu_budget_bytes())
                    ImGui::Text("Nominal transition budget: %.1f MiB",double(budget)*gpu_mib);
                if(const auto budget=nanite_detail::basic_budget_bytes("NANITE_BASIC_PROCESS_BUDGET_MIB"))
                    ImGui::Text("Process footprint: %.1f / %.1f MiB",loading::memory_mib(),double(budget)*gpu_mib);
                if(vis.scratch) {
                    const auto &scratch=*vis.scratch;
                    ImGui::Text("Scratch reused: %.2f MiB | new: %.2f MiB | spare: %.2f MiB",
                        double(scratch.retained_bytes)/1048576.,double(scratch.allocated_bytes)/1048576.,
                        double(scratch.spare_bytes)/1048576.);
                }
                if(vis.metadata) {
                    const auto &metadata=*vis.metadata;
                    constexpr double mib=1./1048576.;
                    ImGui::Text("Metadata reused: %.2f MiB | upload: %.2f MiB",
                        metadata.retained_bytes*mib,metadata.uploaded_bytes*mib);
                    ImGui::Text("Shared tables: %zu | patched: %zu | ranges: %zu",
                        metadata.retained_tables,metadata.patched_tables,metadata.patch_commands);
                    ImGui::Text("Resized in place: %zu | GPU spare: %.2f MiB",
                        metadata.resized_tables,double(metadata.slack_bytes)*mib);
                }
                if(vis.basic_stats_valid) {
                    ImGui::Text(nanite_detail::env_enabled("NANITE_BASIC_COMPACT_RASTER")?
                        "Candidate triangles: %llu":"Submitted triangles: %llu",
                        (unsigned long long)vis.basic_submitted_triangles);
                    ImGui::Text("Selected instance cuts: %llu",(unsigned long long)vis.basic_visible_instances);
                }
                ImGui::Text("Frame time: %.2f ms",1000.f/std::max(ImGui::GetIO().Framerate,1.f));
            }
            if(init::FAILED_WINDOW&&ImGui::Button("Retry chunk loading"))
                init::FAILED_WINDOW.reset();
            init::draw_loading_progress(CAMERA->pos.x,CAMERA->pos.z);
            ImGui::End();
            draw_volume_debug();
            return;
        }
        if (init::CHUNK_MODE) {
            const auto cell = world_chunks::cell_at(CAMERA->pos.x, CAMERA->pos.z, init::CHUNK_SIZE);
            ImGui::Text("Player chunk: %lld, %lld", (long long)cell.x, (long long)cell.z);
            if (init::ARCHIVE_MODE) {
                ImGui::TextUnformatted(init::WORLD_LOADED ? "Persistent world archive: GPU page streaming" : "Mapping compiled world archive");
            } else if (init::FULL_WORLD_MODE) {
                ImGui::TextUnformatted(init::WORLD_LOADED ? "Complete model in memory" : "Bootstrap + full-world import");
            } else {
            ImGui::Text("Resident center: %lld, %lld",
                (long long)init::ACTIVE_WINDOW.cell.x, (long long)init::ACTIVE_WINDOW.cell.z);
            ImGui::Text("CPU loaded ring: c%u | visible target c%u", init::ACTIVE_WINDOW.radius,
                init::ring_limit(init::ACTIVE_WINDOW.cell));
            ImGui::Text("Window cells: %llu (1-ring prefetch halo)", (unsigned long long)init::ACTIVE_WINDOW.count());
            ImGui::Text("Target center: %lld, %lld", (long long)cell.x, (long long)cell.z);
            if (init::REGION_JOB.valid()) ImGui::Text("In flight: (%lld, %lld), r=%u", (long long)init::REQUEST_WINDOW.cell.x, (long long)init::REQUEST_WINDOW.cell.z, init::REQUEST_WINDOW.radius);
            if (init::world_fully_covered(init::ACTIVE_WINDOW)) ImGui::TextUnformatted("Authored world covered");
            }
            if (init::ARCHIVE_MODE) {
                if (init::NANITE->active_renderer()) {
                    const auto &pages = init::NANITE->active_renderer()->generation->pages;
                    ImGui::Text("GPU resident pages: %zu / %zu | queued: %zu",
                        pages.resident_pages.size(), pages.scene.pages.size(),
                        pages.pending_page_requests.size());
                }
            } else {
                ImGui::Text("CPU c0: %s | c1: %s", (init::WORLD_LOADED || (init::ACTIVE_SOURCE && init::ACTIVE_WINDOW.contains(cell))) ? "loaded" : "pending",
                    (init::WORLD_LOADED || (init::ACTIVE_SOURCE && init::ACTIVE_WINDOW.covers({cell, 1u}))) ? "loaded" : "pending");
            }
            ImGui::TextUnformatted(init::REGION_STATUS.c_str());
            ImGui::Checkbox("Chunk borders", &init::SHOW_CHUNK_BORDERS);
            if (init::SHOW_CHUNK_BORDERS)
                ImGui::TextWrapped("Gold c0 | green c1 | blue c2 | gray farther | red pending (8 rings shown)");
            if (init::ACTIVE_SOURCE)
                ImGui::Text("Placements: %zu", init::ACTIVE_SOURCE->retained() + init::ACTIVE_SOURCE->added());
            init::draw_loading_progress(CAMERA->pos.x, CAMERA->pos.z);
            if (init::WORLD_LOADED) {
                ImGui::Text("Source triangles: %zu | pages: %zu", init::NANITE->info.source_triangles, init::NANITE->info.pages);
                ImGui::TextUnformatted(init::ARCHIVE_MODE ?
                    "Geometry pages stream on demand; renderer stays alive" :
                    "Chunks control LOD; model import is finished");
            }
            if (!init::FULL_WORLD_MODE) {
                int distance = int(init::CHUNK_RADIUS);
                if (ImGui::SliderInt(init::ARCHIVE_MODE ? "Detail radius (chunks)" : "Resident radius (chunks)", &distance, 1, 512))
                    init::CHUNK_RADIUS = uint32_t(distance);
            }
            if (init::FAILED_WINDOW && ImGui::Button(init::ARCHIVE_MODE ? "Retry archive preparation" : "Retry chunk loading"))
                init::FAILED_WINDOW.reset();
        }
        if (!init::RENDER_FAILURE.empty())
            ImGui::TextWrapped("%s", init::RENDER_FAILURE.c_str());
        const float actual_radius = init::NANITE->active_renderer() ?
            nanite_get_effective_streaming_radius(init::NANITE->active_renderer()) : 0.f;
        if (init::NANITE->active_renderer() && actual_radius != init::NANITE->config.streaming_radius)
            ImGui::Text("Capacity-limited render radius: %.1f m", actual_radius);
        ImGui::Text("Voxel LOD: %zu proxy meshes | %zu stored triangles",
            init::NANITE->info.voxel_proxy_meshes, init::NANITE->info.voxel_proxy_triangles);
        ImGui::TextDisabled("LOD uses 3D distance and screen error");
        if (ImGui::SliderFloat("LOD", &init::NANITE->config.lod_pixels, .5f, 16.f))
        {
            if (init::NANITE->active_renderer())
                nanite_set_lod_pixels(init::NANITE->active_renderer(), init::NANITE->config.lod_pixels);
        }
        ImGui::End();
    }
};

namespace init
{
    static bool renderer(bool benchmark)
    {
        init::NANITE = new Nanite();
        if (!benchmark && !ARCHIVE_MODE)
            throw std::runtime_error("Interactive mode requires the full-detail chunk archive; unset NANITE_WORLD_ARCHIVE=0");
        CHUNK_MODE = !benchmark;
        FULL_WORLD_MODE = false;
        world_chunks::validate();
        if (const char *value = std::getenv("NANITE_CHUNK_SIZE"); value && *value) {
            char *end = nullptr;
            CHUNK_SIZE = std::strtof(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(CHUNK_SIZE) ||
                CHUNK_SIZE < 1.f || CHUNK_SIZE > 1024.f)
                throw std::runtime_error("NANITE_CHUNK_SIZE must be 1..1024 meters");
        }
        if (const char *value = std::getenv("NANITE_REGION_RADIUS"); value && *value) {
            char *end = nullptr;
            const float radius = std::strtof(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(radius) ||
                radius < 0.f || radius / CHUNK_SIZE > 512.f)
                throw std::runtime_error("Invalid legacy NANITE_REGION_RADIUS");
            CHUNK_MODE = radius > 0.f;
            FULL_WORLD_MODE = false;
            CHUNK_RADIUS = std::max(1u, uint32_t(std::floor(radius / CHUNK_SIZE)));
        }
        if (const char *value = std::getenv("NANITE_CHUNK_RADIUS"); value && *value) {
            char *end = nullptr;
            const auto radius = std::strtoul(value, &end, 10);
            if (end == value || *end != '\0' || radius < 1u || radius > 512u)
                throw std::runtime_error("NANITE_CHUNK_RADIUS must be 1..512 chunks");
            CHUNK_RADIUS = uint32_t(radius);
            CHUNK_MODE = true;
            FULL_WORLD_MODE = false;
        }
        if (const char *mode = std::getenv("NANITE_WORLD_LOAD"); mode && *mode && !benchmark) {
            if (std::strcmp(mode, "background") == 0 || std::strcmp(mode, "startup") == 0) {
                CHUNK_MODE = FULL_WORLD_MODE = true;
                FULL_WORLD_STARTUP = std::strcmp(mode, "startup") == 0;
            } else if (std::strcmp(mode, "regional") == 0) {
                CHUNK_MODE = true;
                FULL_WORLD_MODE = false;
            } else throw std::runtime_error("NANITE_WORLD_LOAD must be background, startup or regional");
        }
        std::array<float, 3> spawn{};
        // Authored JungleRuins spawn, copied from the in-game camera.
        // Explicit environment overrides and other scenes remain supported.
        const bool jungle_spawn = !benchmark &&
            std::string(MODEL_PATH).find("JungleRuins") != std::string::npos;
        if (jungle_spawn) {
            spawn = {543.822876f, 10.704357f, -809.086304f};
            EXPLICIT_SPAWN = true;
        }
        float spawn_yaw = jungle_spawn ?
            -270.300201f * 0.01745329252f : 0.f;
        float spawn_pitch = jungle_spawn ? 3.093978f * 0.01745329252f : 0.f;
        bool spawn_rotation = jungle_spawn;
        if (const char *value = std::getenv("NANITE_START_ROTATION"); value && *value && !benchmark) {
            char *end = nullptr;
            const float yaw_degrees = std::strtof(value, &end);
            if (end == value || *end != ',' || !std::isfinite(yaw_degrees))
                throw std::runtime_error("NANITE_START_ROTATION must be yaw,pitch in degrees");
            const char *pitch_start = end + 1;
            const float pitch_degrees = std::strtof(pitch_start, &end);
            if (end == pitch_start || *end != '\0' || !std::isfinite(pitch_degrees))
                throw std::runtime_error("NANITE_START_ROTATION must be yaw,pitch in degrees");
            spawn_yaw = std::remainder(yaw_degrees, 360.f) * 0.01745329252f;
            spawn_pitch = std::clamp(pitch_degrees * 0.01745329252f, -1.55f, 1.55f);
            spawn_rotation = true;
        }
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

        if (ARCHIVE_MODE) {
            CHUNK_MODE = true;
            FULL_WORLD_MODE = FULL_WORLD_STARTUP = false;
            EXPLICIT_SPAWN = true; // never search another region or move the player
            BASIC_COMPLETE_ARCHIVE=world_archive::current(ARCHIVE_PATH,MODEL_PATH,CHUNK_SIZE);
            if(CHUNK_RADIUS>(BASIC_COMPLETE_ARCHIVE?512u:16u))
                throw std::runtime_error("Radius above 16 requires a prepared sparse world archive (NANITE_BUILD_WORLD_ARCHIVE=1); maximum 512");
            RENDER_AXES.fill(CHUNK_RADIUS);
            RENDER_CENTER=spawn;
        }
        init::NANITE->config = nanite_default_config();
        init::NANITE->config.world_chunk_size = CHUNK_MODE ? CHUNK_SIZE : 0.f;
        init::NANITE->config.world_chunk_radius = CHUNK_MODE && !FULL_WORLD_MODE ? CHUNK_RADIUS : 0u;
        if (FULL_WORLD_MODE) init::NANITE->config.page_pool_mib = 128u;
        if (ARCHIVE_MODE) {
            // Snapshot streaming and exact render-volume clipping are independent.
            init::NANITE->config.world_chunk_size=0.f;
            init::NANITE->config.world_chunk_radius=0u;
            init::NANITE->config.lod_pixels=.5f;
            init::NANITE->config.page_pool_mib=256u; // hard budget, allocate only actual bytes
        }
        if (const char *pool = std::getenv("NANITE_PAGE_POOL_MIB"); pool && *pool) {
            char *end = nullptr;
            const auto mib = std::strtoul(pool, &end, 10);
            if (end == pool || *end != '\0' || mib == 0u || mib > 4096u)
                throw std::runtime_error("NANITE_PAGE_POOL_MIB must be 1..4096");
            init::NANITE->config.page_pool_mib = uint32_t(mib);
        }
        if (const char *capacity = std::getenv("NANITE_VISIBLE_CLUSTER_CAPACITY"); capacity && *capacity) {
            char *end = nullptr;
            const auto count = std::strtoul(capacity, &end, 10);
            if (end == capacity || *end != '\0' || count == 0u || count > 4194240u)
                throw std::runtime_error("Invalid NANITE_VISIBLE_CLUSTER_CAPACITY");
            init::NANITE->config.visible_cluster_capacity = uint32_t(count);
        }
        // Full-world mode retains the old safe default; the regional
        // importer already bounds geometry and needs no spherical cutoff.
        init::NANITE->config.streaming_radius = CHUNK_MODE ? 0.f : 100.f;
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
            if (CHUNK_MODE && value != 0.f)
                std::fprintf(stderr, "[chunks] ignoring spherical NANITE_STREAMING_RADIUS; use NANITE_CHUNK_RADIUS\n");
            else init::NANITE->config.streaming_radius = value;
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
        // Interactive regional mode never waits for USD, mesh compilation
        // or GPU world uploads. The first presented frame schedules c0.
        // Preserve the deterministic blocking path for explicit startup mode
        // and benchmark runs.
        if (CHUNK_MODE && !FULL_WORLD_STARTUP && !benchmark) {
#if NANITE_DEBUG_TIMING
            if (debug_lod_pixels > 0.f) NANITE->config.lod_pixels = debug_lod_pixels;
#endif
            const auto cell = world_chunks::cell_at(spawn[0], spawn[1], spawn[2], CHUNK_SIZE);
            ACTIVE_WINDOW = REQUEST_WINDOW = {cell, 0u};
            if (!EXPLICIT_SPAWN) {
                const auto center = world_chunks::center(cell, CHUNK_SIZE);
                spawn[0] = float(center[0]);
                spawn[2] = float(center[1]);
            }
            for (int i = 0; i < 3; ++i) {
                renderer::SCENE_INFO.bounds_min[i] = spawn[i] - 4.f;
                renderer::SCENE_INFO.bounds_max[i] = spawn[i] + 4.f;
            }
            NANITE->info = renderer::SCENE_INFO;
            renderer::CAMERA = new Camera(renderer::SCENE_INFO);
            renderer::CAMERA->pos = luisa::make_float3(spawn[0], spawn[1], spawn[2]);
            if (spawn_rotation) {
                renderer::CAMERA->yaw = spawn_yaw;
                renderer::CAMERA->pitch = spawn_pitch;
            }
            REGION_STATUS = "Waiting for first frame";
            return true;
        }

        // Deterministic startup/benchmark path.
        request_region({world_chunks::cell_at(spawn[0], spawn[2], CHUNK_SIZE), 0u}, spawn, FULL_WORLD_STARTUP);
        while (REGION_JOB.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
            if (WINDOW->should_close()) {
                REGION_CANCEL->store(true, std::memory_order_relaxed);
                try { auto abandoned = REGION_JOB.get(); } catch (...) {}
                return false;
            }
            WINDOW->prepare_frame();
            ImGui::SetNextWindowSize(ImVec2(480.f, 540.f), ImGuiCond_FirstUseEver);
            ImGui::Begin("Loading scene");
            draw_loading_progress(spawn[0], spawn[2]);
            ImGui::End();
            WINDOW->render_frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
        auto prepared = REGION_JOB.get();
        REGION_READER = std::move(prepared.reader);
        ACTIVE_SOURCE = prepared.scene;
        ACTIVE_WINDOW = REQUEST_WINDOW = prepared.window;
        WORLD_BOUNDS = prepared.world_bounds;
        WORLD_LOADED = prepared.full_world;
        spawn = prepared.spawn;
        if (prepared.scene->empty()) {
            for (int i = 0; i < 3; ++i) {
                renderer::SCENE_INFO.bounds_min[i] = spawn[i] - 4.f;
                renderer::SCENE_INFO.bounds_max[i] = spawn[i] + 4.f;
            }
        } else {
            model::check(nanite_get_scene_info(prepared.scene->get(), &renderer::SCENE_INFO));
        }
        init::NANITE->info = renderer::SCENE_INFO;
        std::fprintf(stderr, "[nanite] initial region CPU preparation %.1f ms\n", prepared.milliseconds);
        const auto gpu_begin = std::chrono::steady_clock::now();
        if (!prepared.scene->empty()) {
            if (prepared.renderer) init::NANITE->renderer = prepared.renderer.release();
            else init::NANITE->renderer = nanite_create(
                prepared.scene->get(), &init::GPU, &init::STREAM, &init::NANITE->config);
            model::check(bool(init::NANITE->active_renderer()));
            nanite_set_capacity_radius_fallback(init::NANITE->active_renderer(), true);
        }
#if NANITE_DEBUG_TIMING
        if (debug_lod_pixels > 0.f) {
            init::NANITE->config.lod_pixels = debug_lod_pixels;
            nanite_set_lod_pixels(init::NANITE->active_renderer(), debug_lod_pixels);
        }
        if (!CHUNK_MODE && debug_streaming_radius >= 0.f) {
            init::NANITE->config.streaming_radius = debug_streaming_radius;
            nanite_set_streaming_radius(
                init::NANITE->active_renderer(), debug_streaming_radius);
        }
#endif
        std::fprintf(stderr, "[nanite] initial GPU setup %.1f ms\n",
            prepared.gpu_milliseconds + std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - gpu_begin).count());
        renderer::CAMERA = new Camera(renderer::SCENE_INFO);
        if (CHUNK_MODE && !WORLD_LOADED) {
            // The default origin lies on a cell corner, which can put the
            // first view outside the boot cell. Start at its center unless
            // the caller supplied an exact world-space spawn.
            auto &pos = renderer::CAMERA->pos;
            const auto center = world_chunks::center(ACTIVE_WINDOW.cell, CHUNK_SIZE);
            pos.x = float(center[0]);
            pos.z = float(center[1]);
            if (prepared.scene->empty()) pos.y = spawn[1];
            if (EXPLICIT_SPAWN)
                pos = luisa::make_float3(spawn[0], spawn[1], spawn[2]);
        } else if (EXPLICIT_SPAWN) {
            renderer::CAMERA->pos = luisa::make_float3(spawn[0], spawn[1], spawn[2]);
        }
        if (spawn_rotation) {
            renderer::CAMERA->yaw = spawn_yaw;
            renderer::CAMERA->pitch = spawn_pitch;
        }
        REGION_STATUS = WORLD_LOADED ? "Complete model in memory" : "Ready";
        publish_loading_progress();
        if (WORLD_LOADED) REGION_READER.reset();
        if (WORLD_LOADED)
            std::fprintf(stderr, "[world] full model ready: %zu placements\n", ACTIVE_SOURCE->retained() + ACTIVE_SOURCE->added());
        return true;
    }
};

static Shader create_nanite_preview(nanite_renderer *target,const Shader *previous=nullptr)
{
    if (!target)
        return init::shader("Nanite", [](luisa::compute::ImageFloat image) {
            using namespace luisa::compute;
            image.write(dispatch_id().xy(), make_float4(.025f, .025f, .025f, 1.f));
        });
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
        const uint pool_clusters = static_cast<uint>(page_pool.size() / (buffers.packed_pages?1u:NANITE_WORDS_PER_CLUSTER));
        const uint transform_count = static_cast<uint>(transforms.size() / 3u);
        const char *preview = std::getenv("NANITE_PREVIEW_MODE");
        const bool validation_preview = preview && std::strcmp(preview, "validation") == 0;
        const bool depth_preview = preview && std::strcmp(preview, "depth") == 0;
        const bool lod_preview = preview && std::strcmp(preview, "lod") == 0;

        // No captured renderer-local handles or dimensions. Only the
        // preview mode and geometry encoding specialize this executable.
        const bool frame_local=buffers.frame_local_clusters!=0u;
        const bool packed=buffers.packed_pages!=0u;
        using namespace luisa::compute;
        auto compile=[&] {
            return init::GPU.compile<2>([=](ImageFloat image,BufferVar<uint> ids,
                BufferVar<uint4> clusters,BufferVar<uint4> cluster_info,
                BufferVar<uint> counts,BufferVar<uint> depth,BufferVar<uint> page_table,
                BufferVar<uint4> page_pool,UInt width,UInt cluster_capacity,UInt page_count,
                UInt pool_clusters,UInt transform_count) {
            UInt2 xy = dispatch_id().xy();
            UInt pixel = xy.y * width + xy.x;
            UInt id = ids->read(pixel);
            Float4 background = make_float4(.025f, .025f, .025f, 1.f);
            Float4 invalid = make_float4(1.f, 0.f, 1.f, 1.f);
            Float4 color = background;

            if_(id != NANITE_INVALID_ID, [&] {
                UInt cluster_index = id / NANITE_CLUSTER_TRIANGLES;
                UInt triangle_index = id % NANITE_CLUSTER_TRIANGLES;
                UInt limit = cluster_capacity;
                if (frame_local)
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
                            if(packed) {
                                valid=slot<pool_clusters;
                                if_(valid,[&]{valid=cluster.y<page_pool->read(slot).x;});
                            } else {
                                valid = (slot < pool_clusters) &
                                    (cluster.y < pool_clusters - slot);
                            }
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
        };
        using Program=decltype(compile());
        static std::map<uint,std::weak_ptr<Program>> programs;
        const uint variant=uint(validation_preview)|(uint(depth_preview)<<1u)|
            (uint(lod_preview)<<2u)|(uint(frame_local)<<3u)|(uint(packed)<<4u);
        auto program=programs[variant].lock();
        if(!program) {
            program=std::make_shared<Program>(compile());
            programs[variant]=program;
#if NANITE_DEBUG_TIMING
            init::timeline_label("NanitePreview",program->handle());
#endif
        }
        Shader result{};
        result.name="Nanite";
        const auto size=luisa::make_uint2(init::NANITE->config.width,init::NANITE->config.height);
        if(previous&&previous->viewport_texture&&previous->viewport_image&&
           previous->viewport_image.size().x==size.x&&previous->viewport_image.size().y==size.y) {
            result.viewport_image=previous->viewport_image;
            result.viewport_texture=previous->viewport_texture;
        } else {
            result.viewport_image=init::GPU.create_image<float>(PixelStorage::BYTE4,size);
            result.viewport_texture=init::WINDOW->register_texture(
                result.viewport_image,Sampler::linear_point_edge());
        }
        result.bound_handle=program->handle();
        result.bound_dispatch=[program,ids,clusters,cluster_info,counts,depth,page_table,page_pool,
                width=buffers.width,cluster_capacity,page_count,pool_clusters,transform_count]
                (Stream &stream,const Image<float> &image) {
            stream << (*program)(image,ids,clusters,cluster_info,counts,depth,page_table,page_pool,
                width,cluster_capacity,page_count,pool_clusters,transform_count).dispatch(image.size());
        };
        return result;
}

static bool poll_retired_basic_region()
{
    using namespace init;
    if(!RETIRED_REGION)return true;
    auto &old=*RETIRED_REGION;
    if(!old.event.is_completed(old.fence))return false;
    if(old.renderer&&old.renderer->generation&&old.renderer->generation->pages.decode_future.valid()&&
        old.renderer->generation->pages.decode_future.wait_for(std::chrono::seconds(0))!=std::future_status::ready)
        return false;
    old.preview.unregister(WINDOW);
    // All old raster, preview and residency commands precede the fence.
    // Avoid nanite_destroy's whole-stream synchronization here.
    delete old.renderer.release();
    RETIRED_REGION.reset();
    return true;
}

static void service_basic_region()
{
    using namespace init;
    // Keep at most one retired region. Do not start a third snapshot while
    // old GPU resources or their asynchronous decoder are still in flight.
    if(!poll_retired_basic_region())return;
    const auto pos=::renderer::CAMERA->pos;
    const std::array<float,3> wanted{pos.x,pos.y,pos.z};
    const ChunkWindow target=stream_window(wanted);
    if (FAILED_WINDOW && *FAILED_WINDOW!=target) FAILED_WINDOW.reset();
    if(REGION_JOB.valid()&&REGION_CANCEL&&
        (CHUNKS_FROZEN||(!CHUNK_RADIUS_EDITING&&REQUEST_WINDOW.axes!=target.axes)))
        REGION_CANCEL->store(true,std::memory_order_relaxed);

    // Keep the resident snapshot visible during movement. The fragment
    // cutoff follows the live (or frozen) render volume, not this snapshot.
    if(REGION_JOB.valid() &&
        REGION_JOB.wait_for(std::chrono::milliseconds(0))==std::future_status::ready) {
        try {
            auto prepared=REGION_JOB.get();
            REGION_READER=prepared.reader;
            auto distance=[&](const ChunkWindow &w) {
                const double x=double(w.cell.x)-target.cell.x,y=double(w.cell.y)-target.cell.y,z=double(w.cell.z)-target.cell.z;
                return x*x+y*y+z*z;
            };
            if(!CHUNKS_FROZEN&&prepared.window.axes==target.axes&&
                (!BASIC_REGION_READY||ACTIVE_WINDOW.axes!=target.axes||
                 distance(prepared.window)<=distance(ACTIVE_WINDOW))) {
                if(prepared.scene==ACTIVE_SOURCE) {
                    ACTIVE_WINDOW=prepared.window;
                    BASIC_REGION_READY=true;
                    REGION_STATUS="Resident geometry unchanged";
                    if(LOAD_PROGRESS)LOAD_PROGRESS->publish({});
                    return;
                }
                std::unique_ptr<nanite_renderer,decltype(&nanite_destroy)> next(nullptr,nanite_destroy);
                nanite_scene_info info{};
                if(!prepared.scene->empty()) {
                    model::check(nanite_get_scene_info(prepared.scene->get(),&info));
                    if(prepared.renderer)next=std::move(prepared.renderer);
                    else next.reset(nanite_create_reusing(prepared.scene->get(),&GPU,&STREAM,&STREAM,
                        &NANITE->config,NANITE->active_renderer()));
                    model::check(bool(next));
                }
                if(next&&NANITE->active_renderer())
                    model::check(nanite_migrate_basic_pages(next.get(),NANITE->active_renderer()));
                if(next) {
                    const auto &new_memory=next->generation->vis.inventory;
                    BASIC_LAST_TRANSITION_GPU_BYTES=NANITE->active_renderer()?
                        new_memory.union_bytes(NANITE->active_renderer()->generation->vis.inventory):new_memory.total;
                    BASIC_PEAK_TRANSITION_GPU_BYTES=std::max(BASIC_PEAK_TRANSITION_GPU_BYTES,BASIC_LAST_TRANSITION_GPU_BYTES);
                    std::fprintf(stderr,"[basic-memory] candidate %.2f MiB; unique old + new %.2f MiB\n",
                        double(new_memory.total)/1048576.,double(BASIC_LAST_TRANSITION_GPU_BYTES)/1048576.);
                }
                auto preview=create_nanite_preview(next.get(),&SHADERS[2]);
                // A vacant candidate permits the stable handle to survive
                // an empty region without exposing a fake active renderer.
                const bool keep_handle=NANITE->renderer&&
                    nanite_detail::env_enabled("NANITE_BASIC_PERMANENT_RENDERER");
                if(keep_handle&&!next)next=PreparedRenderer{new nanite_renderer,nanite_destroy};
                auto retire_event=GPU.create_event();
                auto retire_signal=retire_event.signal();
                const uint64_t retire_fence=retire_signal.fence;
                // All old frame commands have already been submitted on
                // STREAM. Patch shared table ranges only here, never from
                // the worker's upload stream. Discarded jobs remain read-only.
                if(next&&next->generation)model::check(nanite_publish_basic_metadata(next.get(),NANITE->active_renderer()));
                STREAM << std::move(retire_signal);
                // The texture registration belongs to the new preview
                // if both generations use the same persistent image.
                if(preview.viewport_texture==SHADERS[2].viewport_texture)
                    SHADERS[2].viewport_texture=0u;
                PreparedRenderer retired{nullptr,nanite_destroy};
                if(keep_handle) {
                    // Neither generation is relocated: callbacks and CPU
                    // readbacks remain valid until the retirement fence.
                    NANITE->renderer->generation.swap(next->generation);
                    retired=std::move(next);
                } else {
                    retired.reset(NANITE->renderer);
                    NANITE->renderer=next.release();
                }
                RETIRED_REGION.emplace(RetiredRegion{
                    std::move(retired),std::move(SHADERS[2]),
                    std::move(retire_event),retire_fence});
                SHADERS[2]=std::move(preview);
                PREVIEW_READY=false;
                if(NANITE->active_renderer())nanite_set_lod_pixels(NANITE->active_renderer(),NANITE->config.lod_pixels);
                NANITE->info=info;
                ACTIVE_SOURCE=std::move(prepared.scene);
                ACTIVE_WINDOW=prepared.window;
                BASIC_REGION_READY=true;
                REGION_STATUS="Streaming snapshot ready";
                if(LOAD_PROGRESS)LOAD_PROGRESS->publish({});
            } else {
                // Retain the current complete window; the new cache entries
                // are durable even if the requested snapshot was superseded.
                // The worker has synchronized the upload stream; this
                // unpublished renderer has no runtime draws or decode job.
                delete prepared.renderer.release();
                REGION_STATUS="Discarded superseded chunk sphere";
            }
        } catch(const world_chunks::Cancelled &) {
            REGION_STATUS="Cancelled superseded chunk sphere";
        } catch(const std::exception &error) {
            if(REQUEST_WINDOW==target) {
                FAILED_WINDOW=target;
                REGION_STATUS=std::string("Chunk load failed: ")+error.what();
                if(LOAD_PROGRESS)LOAD_PROGRESS->fail(REGION_STATUS);
                std::fprintf(stderr,"[chunks] %s\n",REGION_STATUS.c_str());
            }
        }
    }
    if(!CHUNKS_FROZEN&&!CHUNK_RADIUS_EDITING&&(!BASIC_REGION_READY||ACTIVE_WINDOW!=target)&&!REGION_JOB.valid()&&!FAILED_WINDOW)
        request_region(target,wanted,false);
}

static void service_world_region()
{
    using namespace init;
    if(ARCHIVE_MODE) { service_basic_region(); return; }
    if (!CHUNK_MODE || WORLD_LOADED) return;
    const auto pos = ::renderer::CAMERA->pos;
    const auto player = world_chunks::cell_at(pos.x, pos.z, CHUNK_SIZE);
    const ChunkWindow target = !ACTIVE_SOURCE ? ChunkWindow{player, 0u} :
        (FULL_WORLD_MODE ? ACTIVE_WINDOW : next_chunk_window(player));
    // A failed window remains stable until a different cell is entered or
    // the user explicitly retries. No repeated allocation failures per frame.
    if (!ARCHIVE_MODE && (!FULL_WORLD_MODE || !ACTIVE_SOURCE) &&
        FAILED_WINDOW && *FAILED_WINDOW != target) FAILED_WINDOW.reset();
    // Cancel only work that has become entirely irrelevant, not normal
    // one-cell motion. Retain the old renderer until a useful job publishes.
    if (ACTIVE_SOURCE && !FULL_WORLD_MODE && REGION_JOB.valid() && REGION_CANCEL &&
        (REQUEST_WINDOW.radius > CHUNK_RADIUS + 1u ||
         (!REQUEST_WINDOW.contains(player) && !ACTIVE_WINDOW.contains(player))))
        REGION_CANCEL->store(true, std::memory_order_relaxed);
    if (REGION_JOB.valid() &&
        REGION_JOB.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
        try {
            auto prepared = REGION_JOB.get();
            REGION_READER = prepared.reader;
            WORLD_BOUNDS = prepared.world_bounds;
            const bool first = !ACTIVE_SOURCE;
            const bool unmoved = pos.x == REQUEST_SPAWN[0] &&
                pos.y == REQUEST_SPAWN[1] && pos.z == REQUEST_SPAWN[2];
            const bool adopt_spawn = first && !EXPLICIT_SPAWN && unmoved;
            // c0 is a valid first result even if the empty placeholder has
            // identical coordinates. Never teleport a player who has moved.
            if (prepared.full_world || (prepared.window.radius <= CHUNK_RADIUS + 1u &&
                (first ? (adopt_spawn || prepared.window.contains(player)) :
                    world_chunks::can_publish_bounded(ACTIVE_WINDOW, prepared.window, player)))) {
                nanite_scene_info info{};
                std::unique_ptr<nanite_renderer, decltype(&nanite_destroy)> next(nullptr, nanite_destroy);
                const auto begin = std::chrono::steady_clock::now();
                const bool unchanged = ACTIVE_SOURCE &&
                    prepared.scene->added() == 0u &&
                    prepared.scene->retained() == ACTIVE_SOURCE->retained() + ACTIVE_SOURCE->added();
                if (unchanged) {
                    // Walking across a window boundary can leave the actual
                    // geometry set unchanged (empty cells or a large mesh).
                    // In that case there is no GPU work or pipeline rebuild.
                    info = NANITE->info;
                } else {
                    if (!prepared.scene->empty()) {
                        model::check(nanite_get_scene_info(prepared.scene->get(), &info));
                        if (prepared.renderer) next = std::move(prepared.renderer);
                        else next.reset(nanite_create(prepared.scene->get(), &GPU, &STREAM, &NANITE->config));
                        model::check(bool(next));
                        nanite_set_lod_pixels(next.get(), NANITE->config.lod_pixels);
                        nanite_set_world_chunk_radius(next.get(), FULL_WORLD_MODE ? 0u : CHUNK_RADIUS);
                        // Preserve regional publication even when the requested view exceeds
                        // bounded transient queues. Strict benchmark modes still disable fallback.
                        nanite_set_capacity_radius_fallback(next.get(), true);
                        const auto &remap = prepared.scene->previous_mesh_remap();
                        if (NANITE->active_renderer() && !remap.empty())
                            model::check(nanite_migrate_residency(next.get(), NANITE->active_renderer(),
                                remap.data(), remap.size()));
                        // Transactional handoff: the new scene must render
                        // successfully before the old renderer is released.
                        // A first result may be in the inferred spawn cell;
                        // render it in the next normal frame after adopting
                        // the camera. Subsequent replacements are validated.
                        if (!first) {
                            const auto view = ::renderer::CAMERA->view();
                            model::check(nanite_render(next.get(), &view));
                        }
                    }
                    auto preview = create_nanite_preview(next.get());
                    STREAM << luisa::compute::synchronize();
                    SHADERS[2].unregister(WINDOW);
                    SHADERS[2] = std::move(preview);
                    PREVIEW_READY = false;
                    auto old = NANITE->renderer;
                    NANITE->renderer = next.release();
                    nanite_destroy(old);
                }
                if (first && !prepared.scene->empty()) {
                    Camera scene_camera(info);
                    ::renderer::CAMERA->radius = scene_camera.radius;
                    if (adopt_spawn) {
                        const auto center = world_chunks::center(prepared.window.cell, CHUNK_SIZE);
                        ::renderer::CAMERA->pos = luisa::make_float3(
                            float(center[0]), ARCHIVE_MODE ? prepared.spawn[1] : scene_camera.pos.y,
                            float(center[1]));
                    }
                } else if (first && adopt_spawn) {
                    const auto center = world_chunks::center(prepared.window.cell, CHUNK_SIZE);
                    ::renderer::CAMERA->pos = luisa::make_float3(
                        float(center[0]), prepared.spawn[1], float(center[1]));
                }
                const auto shared_cells = first ? 0u : world_chunks::overlap(ACTIVE_WINDOW, prepared.window);
                if (prepared.full_world) {
                    std::fprintf(stderr, "[world] complete model: %zu placements; %zu reused compiled meshes; CPU=%.1f ms GPU background=%.1f ms handoff=%.1f ms\n",
                        prepared.scene->retained() + prepared.scene->added(), prepared.scene->reused_meshes(),
                        prepared.milliseconds, prepared.gpu_milliseconds, std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - begin).count());
                } else std::fprintf(stderr,
                    "[chunks] center=(%lld,%lld) keep=%llu enter=%llu leave=%llu "
                    "placements retained=%zu added=%zu meshes reused=%zu proxies reused=%zu "
                    "CPU=%.1f ms GPU=%.1f ms\n",
                    (long long)prepared.window.cell.x, (long long)prepared.window.cell.z,
                    (unsigned long long)shared_cells,
                    (unsigned long long)(prepared.window.count() - shared_cells),
                    (unsigned long long)(first ? 0u : ACTIVE_WINDOW.count() - shared_cells),
                    prepared.scene->retained(), prepared.scene->added(),
                    prepared.scene->reused_meshes(), prepared.scene->reused_chunks(),
                    prepared.milliseconds, std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - begin).count());
                NANITE->info = info;
                ::renderer::SCENE_INFO = info;
                ACTIVE_WINDOW = prepared.window;
                ACTIVE_SOURCE = std::move(prepared.scene);
                WORLD_LOADED = prepared.full_world;
                REGION_STATUS = ARCHIVE_MODE ? "Persistent archive ready" :
                    (WORLD_LOADED ? "Complete model in memory" : "Ready");
                publish_loading_progress();
                if (WORLD_LOADED) REGION_READER.reset();
                if (first) {
                    if (ARCHIVE_MODE)
                        std::fprintf(stderr, "[startup] persistent renderer ready %.1f ms; no further regional renderer rebuilds\n", startup_ms());
                    return; // recalculate player cell next frame
                }
            } else {
                REGION_STATUS = "Superseded chunk request discarded";
            }
        } catch (const world_chunks::Cancelled &) {
            REGION_STATUS = "Superseded chunk request cancelled";
        } catch (const std::exception &error) {
            FAILED_WINDOW = REQUEST_WINDOW;
            REGION_STATUS = std::string("Chunk load failed: ") + error.what();
            if (LOAD_PROGRESS) LOAD_PROGRESS->fail(REGION_STATUS);
            std::fprintf(stderr, "[chunks] %s\n", REGION_STATUS.c_str());
        }
    }
    if (!ACTIVE_SOURCE) {
        if (!REGION_JOB.valid() && !FAILED_WINDOW)
            request_region(target, {pos.x, pos.y, pos.z}, ARCHIVE_MODE);
        return;
    }
    if (FULL_WORLD_MODE) {
        if (!WORLD_LOADED && !REGION_JOB.valid() && !FAILED_WINDOW)
            request_region(ACTIVE_WINDOW, {pos.x, pos.y, pos.z}, true);
        return;
    }
    // Re-evaluate the player-centered target after every publication.
    // The scheduler first catches up to the player, then expands.
    const ChunkWindow next_target = next_chunk_window(player);
    if (!REGION_JOB.valid() && next_target != ACTIVE_WINDOW &&
        (!FAILED_WINDOW || *FAILED_WINDOW != next_target))
        request_region(next_target, {pos.x, pos.y, pos.z});
    else if (!REGION_JOB.valid() && next_target == ACTIVE_WINDOW)
        REGION_STATUS = "Ready";
}

int main(int argc, char **argv)
{
    try
    {
        if (const char *scene = std::getenv("LUISA_SCENE_PATH");
            scene && scene[0] != '\0')
            init::MODEL_PATH = scene;
        init::USD_EXECUTABLE = argv[0];
        if(argc>1&&std::strcmp(argv[1],"--cook-hlod")==0) {
            if(argc!=4)throw std::runtime_error("Usage: --cook-hlod BASE_ARCHIVE 2|4|8|all");
            const auto checkpoint=[]{
                if(loading::memory_mib()>6144.)throw std::runtime_error("HLOD cook exceeded process memory limit");
            };
            bool cooked=false;
            if(std::strcmp(argv[3],"all")==0) {
                for(uint32_t factor:{2u,4u,8u})cooked=world_hlod::cook(argv[2],factor,checkpoint)||cooked;
            } else {
                char *end=nullptr;
                const auto factor=std::strtoul(argv[3],&end,10);
                if(end==argv[3]||*end||(factor!=2u&&factor!=4u&&factor!=8u))
                    throw std::runtime_error("HLOD factor must be 2, 4, 8 or all");
                cooked=world_hlod::cook(argv[2],uint32_t(factor),checkpoint);
            }
            if(!cooked)throw std::runtime_error("No eligible HLOD tiles");
            return 0;
        }
        const bool regional_cook=argc>1&&std::strcmp(argv[1],"--cook-region")==0;
        if (regional_cook || (argc > 1 && std::strcmp(argv[1], "--cook-world") == 0)) {
            if (argc != (regional_cook?9:5))
                throw std::runtime_error("Invalid cooker arguments");
            char *end = nullptr;
            const float size = std::strtof(argv[4], &end);
            if (end == argv[4] || *end != '\0' || !std::isfinite(size) || size < 1.f || size > 1024.f)
                throw std::runtime_error("Invalid cooker chunk size");
            // This process never initializes Luisa, MoltenVK or ImGui.
            // Limit its footprint on low-memory machines at cooperative
            // checkpoints; zero permits an explicit unrestricted cook.
            double limit_mib = 6144.;
            if (const char *limit = std::getenv("NANITE_COOK_MEMORY_MIB"); limit && *limit) {
                char *tail = nullptr;
                limit_mib = std::strtod(limit, &tail);
                if (tail == limit || *tail != '\0' || !std::isfinite(limit_mib) || limit_mib < 0.)
                    throw std::runtime_error("Invalid NANITE_COOK_MEMORY_MIB");
            }
            auto last = std::chrono::steady_clock::now() - std::chrono::seconds(1);
            auto checkpoint = [&] {
                const auto now = std::chrono::steady_clock::now();
                if (now - last < std::chrono::milliseconds(100)) return;
                last = now;
                const double footprint = loading::memory_mib();
                if (limit_mib > 0. && footprint >= limit_mib)
                    throw std::runtime_error("World cooker exceeded process memory limit");
            };
            auto progress = std::make_shared<loading::Progress>(size);
            if(regional_cook) {
                regional_chunks::Cell center{};
                for(unsigned k=0;k<3;++k) {
                    char *tail=nullptr;
                    const auto n=std::strtoll(argv[5+k],&tail,10);
                    if(tail==argv[5+k]||*tail||n< -1073741824ll||n>1073741824ll)
                        throw std::runtime_error("Invalid regional cell coordinate");
                    center[k]=n;
                }
                char *tail=nullptr;
                const auto radius=std::strtoul(argv[8],&tail,10);
                if(tail==argv[8]||*tail||radius<1u||radius>16u)
                    throw std::runtime_error("Invalid regional chunk radius");
                model::register_usd_plugins(argv[0]);
                openusd::ImportObserver observer;
                observer.progress=[progress](const char *phase,uint64_t done,uint64_t total,
                                             uint64_t detail,uint64_t detail_total) {
                    progress->report(phase,done,total,detail,detail_total);
                };
                observer.placement=[progress](double x,double z,unsigned event) {
                    progress->placement(x,z,event);
                };
                regional_chunks::cook(argv[2],argv[3],size,center,uint32_t(radius),checkpoint,observer);
            } else init::cook_world_archive(argv[2], argv[3], size, checkpoint, progress);
            return 0;
        }
        // A cooked world is independent of the source USD at runtime.
        // Automatically use the sibling archive when it exists; an explicit
        // NANITE_WORLD_ARCHIVE path can point elsewhere.
        init::ARCHIVE_PATH = std::string(init::MODEL_PATH) + ".nanite-world";
        if (const char *archive = std::getenv("NANITE_WORLD_ARCHIVE"); archive && *archive) {
            if (std::strcmp(archive, "0") == 0) init::ARCHIVE_PATH.clear();
            else init::ARCHIVE_PATH = archive;
        }
        if (const char *build = std::getenv("NANITE_BUILD_WORLD_ARCHIVE"); build && *build &&
            std::strcmp(build, "0") != 0) {
            if (std::strcmp(build, "1") != 0) init::ARCHIVE_PATH = build;
            if (init::ARCHIVE_PATH.empty())
                throw std::runtime_error("Set a destination for NANITE_BUILD_WORLD_ARCHIVE");
            float chunk_size = 8.f;
            if (const char *value = std::getenv("NANITE_CHUNK_SIZE"); value && *value) {
                char *end = nullptr;
                chunk_size = std::strtof(value, &end);
                if (end == value || *end != '\0' || !std::isfinite(chunk_size) ||
                    chunk_size < 1.f || chunk_size > 1024.f)
                    throw std::runtime_error("Invalid NANITE_CHUNK_SIZE");
            }
            cook_process::run(init::USD_EXECUTABLE, init::MODEL_PATH,
                init::ARCHIVE_PATH, chunk_size, {});
            return 0;
        }
        // Interactive startup cooks only missing cells; full-world cooking is explicit.
        init::ARCHIVE_MODE = !init::ARCHIVE_PATH.empty();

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
        // Benchmarks retain the existing deterministic raw-scene path.
        if (benchmark_frame_limit) init::ARCHIVE_MODE = false;
        luisa::log_level_warning();
#if NANITE_DEBUG_TIMING
        init::enable_gpu_timeline();
#endif
        init::luisa(argv);
        init::imgui();
        init::USD_EXECUTABLE = argv[0];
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

        init::SHADERS[2] = create_nanite_preview(init::NANITE->active_renderer());
#if NANITE_DEBUG_TIMING
        init::timeline_label("NanitePreview", init::SHADERS[2].handle());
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

        // service_world_region schedules the first import after presentation.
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
            {
                auto &camera=*renderer::CAMERA;
                camera.update();
            }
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
                nanite_set_lod_pixels(init::NANITE->active_renderer(), pixels);
            }
#endif
            const auto pos=renderer::CAMERA->pos;
            if(init::ARCHIVE_MODE) {
                if(!init::CHUNKS_FROZEN)init::RENDER_CENTER={pos.x,pos.y,pos.z};
                for(unsigned k=0;k<3;++k) {
                    view.render_center[k]=init::RENDER_CENTER[k];
                    view.render_axes[k]=float(init::RENDER_AXES[k])*init::CHUNK_SIZE;
                }
                view.debug_render_cells=init::SHOW_RENDER_CHUNKS?1u:0u;
            }
            init::FRAME_RENDERED = !init::ARCHIVE_MODE || init::BASIC_REGION_READY;
            if(!init::FRAME_RENDERED)init::PREVIEW_READY=false;
            if (!init::ARCHIVE_MODE && init::NANITE->active_renderer() && init::CHUNK_MODE && !init::FULL_WORLD_MODE)
                nanite_set_world_chunk_radius(init::NANITE->active_renderer(), init::CHUNK_RADIUS);
            if (init::FRAME_RENDERED && init::NANITE->active_renderer() && !nanite_render(init::NANITE->active_renderer(), &view)) {
                const std::string error = nanite_error();
                // Only recover from the known pre-submission capacity check.
                // Other GPU or geometry errors remain fatal and visible.
                if (!init::CHUNK_MODE ||
                    error.find("Visible scene work exceeds Nanite's bounded GPU capacity") == std::string::npos)
                    throw std::runtime_error(error);
                init::FRAME_RENDERED = false;
                init::RENDER_FAILURE = "Chunk window exceeds renderer capacity. Reduce render distance.";
            } else init::RENDER_FAILURE.clear();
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
            if (frame == 0u)
                std::fprintf(stderr, "[startup] first interactive frame %.1f ms\n", init::startup_ms());
            if (!init::FIRST_GEOMETRY_PRESENTED && init::NANITE->active_renderer() &&
                init::FRAME_RENDERED && init::PREVIEW_READY &&
                !init::NANITE->active_renderer()->generation->pages.resident_pages.empty()) {
                init::FIRST_GEOMETRY_PRESENTED = true;
                std::fprintf(stderr, "[startup] first frame with resident geometry submitted %.1f ms\n", init::startup_ms());
            }
#if NANITE_DEBUG_TIMING
            const auto render_frame_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/present");
#endif

            // Event polling is non-blocking; service every frame so nearby
            // page requests don't wait four presentations per hierarchy level.
            if (++frame % (init::CHUNK_MODE ? 1u : 4u) == 0u)
            {
                if (init::NANITE->active_renderer() && init::FRAME_RENDERED)
                    model::check(nanite_service(init::NANITE->active_renderer()));
#if NANITE_DEBUG_TIMING
                init::timeline_mark("frame=" + std::to_string(frame) + "/page_service");
#endif
            }
#if NANITE_DEBUG_TIMING
            // The frame's timing data belongs to the renderer that drew
            // it, not to the next renderer installed at the frame boundary.
            nanite_debug_timings timings{};
            if (init::NANITE->active_renderer())
                model::check(nanite_get_debug_timings(init::NANITE->active_renderer(), &timings));
#endif
            service_world_region();
#if NANITE_DEBUG_TIMING
            const auto frame_done = init::debug_clock::now();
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
        if (init::REGION_JOB.valid()) {
            if (init::REGION_CANCEL)
                init::REGION_CANCEL->store(true, std::memory_order_relaxed);
            // Consume the result while the runtime stream/device are alive.
            try { auto abandoned = init::REGION_JOB.get(); } catch (...) {}
        }
        if(init::RETIRED_REGION) {
            init::RETIRED_REGION->preview.unregister(init::WINDOW);
            init::RETIRED_REGION.reset(); // shutdown may wait for outstanding decode
        }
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
