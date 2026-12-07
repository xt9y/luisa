#include "sources/init.h"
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

#define CGLTF_IMPLEMENTATION
#include "cgltf/cgltf.h"
#undef CGLTF_IMPLEMENTATION

#define NANITE_IMPLEMENTATION
#include "nanite.h"
#undef NANITE_IMPLEMENTATION

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace lcompute = luisa::compute;
using luisa::float3;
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

namespace model
{
// Memory-mapped GLB input
static cgltf_result map(
    const cgltf_memory_options *,
    const cgltf_file_options *,
    const char *path,
    cgltf_size *size,
    void **data)
{
#ifdef _WIN32
    HANDLE file = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
    );

    if (file == INVALID_HANDLE_VALUE)
        return cgltf_result_file_not_found;

    LARGE_INTEGER info{};

    if (!GetFileSizeEx(file, &info) || info.QuadPart <= 0) {
        CloseHandle(file);
        return cgltf_result_io_error;
    }

    *size = static_cast<cgltf_size>(info.QuadPart);

    HANDLE mapping = CreateFileMappingA(
        file, nullptr, PAGE_READONLY, 0, 0, nullptr
    );

    CloseHandle(file);

    if (!mapping)
        return cgltf_result_io_error;

    *data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);

    CloseHandle(mapping);

    if (!*data)
        return cgltf_result_io_error;
#else
    int fd = open(path, O_RDONLY);

    if (fd < 0)
        return cgltf_result_file_not_found;

    struct stat info{};

    if (fstat(fd, &info) != 0 || info.st_size <= 0) {
        close(fd);
        return cgltf_result_io_error;
    }

    *size = static_cast<cgltf_size>(info.st_size);

    *data = mmap(
        nullptr, *size, PROT_READ, MAP_PRIVATE, fd, 0
    );

    close(fd);

    if (*data == MAP_FAILED)
        return cgltf_result_io_error;
#endif

    return cgltf_result_success;
}

static void unmap(
    const cgltf_memory_options *,
    const cgltf_file_options *,
    void *data,
    cgltf_size size)
{
    if (!data) return;

#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    munmap(data, size);
#endif
}

using GLB = std::unique_ptr<cgltf_data, decltype(&cgltf_free)>;

static GLB load(const char *path)
{
    cgltf_options options{};
    options.type = cgltf_file_type_glb;
    options.file.read = map;
    options.file.release = unmap;

    cgltf_data *raw = nullptr;

    if (cgltf_parse_file(&options, path, &raw)
        != cgltf_result_success)
        throw std::runtime_error("GLB parsing failed");

    GLB scene(raw, cgltf_free);

    if (scene->buffers_count != 1 ||
        scene->buffers[0].uri != nullptr ||
        scene->bin == nullptr)
        throw std::runtime_error("Expected embedded GLB buffer");

    if (cgltf_load_buffers(&options, scene.get(), nullptr)
        != cgltf_result_success)
        throw std::runtime_error("GLB buffer loading failed");

    return scene;
}

using Scene = std::unique_ptr<nanite_scene, decltype(&nanite_scene_destroy)>;

static void check(int ok)
{
    if (!ok) throw std::runtime_error(nanite_error());
}

static std::vector<float> unpack(const cgltf_accessor *a, size_t n, size_t components)
{
    if (!a) return {};
    if (a->count != n || cgltf_num_components(a->type) != components ||
        (a->buffer_view && a->buffer_view->has_meshopt_compression) ||
        n > std::numeric_limits<size_t>::max() / components)
        throw std::runtime_error("Unsupported GLB attribute");
    std::vector<float> data(n * components);
    if (cgltf_accessor_unpack_floats(a, data.data(), data.size()) != data.size())
        throw std::runtime_error("Attribute unpack failed");
    return data;
}

static uint add_mesh(nanite_scene *scene, const cgltf_data &model, const cgltf_primitive &p)
{
    auto *pos = cgltf_find_accessor(&p, cgltf_attribute_type_position, 0);
    if (!pos || !pos->count || pos->type != cgltf_type_vec3 ||
        p.has_draco_mesh_compression || p.targets_count ||
        (p.indices && p.indices->buffer_view && p.indices->buffer_view->has_meshopt_compression))
        throw std::runtime_error("Unsupported GLB primitive");

    auto positions = unpack(pos, pos->count, 3);
    auto normals = unpack(cgltf_find_accessor(&p, cgltf_attribute_type_normal, 0), pos->count, 3);
    auto uvs = unpack(cgltf_find_accessor(&p, cgltf_attribute_type_texcoord, 0), pos->count, 2);
    std::vector<uint32_t> indices;
    if (p.indices) {
        if (!p.indices->count) throw std::runtime_error("Empty index accessor");
        indices.resize(p.indices->count);
        if (cgltf_accessor_unpack_indices(p.indices, indices.data(), sizeof(uint32_t), indices.size()) != indices.size())
            throw std::runtime_error("Index unpack failed");
    }

    nanite_mesh mesh{};
    mesh.vertex_count = pos->count;
    mesh.positions = positions.data();
    mesh.normals = normals.empty() ? nullptr : normals.data();
    mesh.uvs = uvs.empty() ? nullptr : uvs.data();
    mesh.index_count = indices.size();
    mesh.indices = indices.empty() ? nullptr : indices.data();
    mesh.material_id = p.material ? uint(p.material - model.materials) : NANITE_INVALID_ID;
    mesh.base_color[0] = mesh.base_color[1] = mesh.base_color[2] = .7f;
    mesh.base_color[3] = 1.f;
    if (p.material && p.material->has_pbr_metallic_roughness)
        std::copy_n(p.material->pbr_metallic_roughness.base_color_factor, 3, mesh.base_color);

    uint id = nanite_add_mesh(scene, &mesh);
    check(id != NANITE_INVALID_ID);
    return id;
}

static Scene build(const cgltf_data &model)
{
    Scene scene(nanite_scene_create(), nanite_scene_destroy);
    check(bool(scene));
    std::vector<std::vector<uint>> ids(model.meshes_count);
    for (size_t i = 0; i < model.meshes_count; ++i)
        ids[i].resize(model.meshes[i].primitives_count, NANITE_INVALID_ID);

    auto visit = [&](auto &&self, const cgltf_node *node) -> void {
        if (node->mesh) {
            if (node->skin || node->has_mesh_gpu_instancing)
                throw std::runtime_error("Only static nodes supported");
            float transform[16];
            cgltf_node_transform_world(node, transform);
            auto &mesh_ids = ids[node->mesh - model.meshes];
            for (size_t j = 0; j < node->mesh->primitives_count; ++j) {
                const auto &p = node->mesh->primitives[j];
                if (p.type != cgltf_primitive_type_triangles) continue;
                uint &id = mesh_ids[j];
                if (id == NANITE_INVALID_ID) id = add_mesh(scene.get(), model, p);
                check(nanite_add_instance(scene.get(), id, transform));
            }
        }
        for (size_t i = 0; i < node->children_count; ++i)
            self(self, node->children[i]);
    };

    auto *active = model.scene ? model.scene : (model.scenes_count ? model.scenes : nullptr);
    if (active) {
        for (size_t i = 0; i < active->nodes_count; ++i) visit(visit, active->nodes[i]);
    } else {
        for (size_t i = 0; i < model.nodes_count; ++i)
            if (!model.nodes[i].parent) visit(visit, &model.nodes[i]);
    }
    return scene;
}

static Scene load_scene(const char *path)
{
    auto start = std::chrono::steady_clock::now();
    auto model = load(path);

    double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();

    std::printf("GLB load: %.3f ms\n", ms);
    std::printf("Meshes: %zu\n", model->meshes_count);
    std::printf("Nodes: %zu\n", model->nodes_count);
    std::printf("Materials: %zu\n", model->materials_count);
    std::printf("Binary: %.2f MB\n", model->bin_size / 1048576.0);

    size_t triangles = 0;
    size_t vertices = 0;

    for (size_t i = 0; i < model->meshes_count; ++i)
    {
        auto &mesh = model->meshes[i];
        for (size_t j = 0; j < mesh.primitives_count; ++j)
        {
            auto &primitive = mesh.primitives[j];
            if (primitive.type != cgltf_primitive_type_triangles) continue;

            size_t count = 0;

            for (size_t k = 0; k < primitive.attributes_count; ++k)
            {
                auto &attribute = primitive.attributes[k];
                if (attribute.type == cgltf_attribute_type_position) count = attribute.data->count;
            }

            vertices += count;
            triangles += primitive.indices ? primitive.indices->count / 3 : count / 3;
        }
    }

    std::printf("Vertices: %zu\n", vertices);
    std::printf("Triangles: %zu\n", triangles);

    std::printf("Building hierarchy...\n");
    auto begin = std::chrono::steady_clock::now();

    auto scene = build(*model);

    double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin
    ).count();

    std::printf("Nanite build:    %.3f ms\n", elapsed);
    nanite_scene_info info{};
    check(nanite_get_scene_info(scene.get(), &info));
    std::printf("Clusters:        %zu\n", info.clusters);
    std::printf("Groups:          %zu\n", info.groups);
    std::printf("Nodes:           %zu\n", info.nodes);
    std::printf("Pages:           %zu\n", info.pages);
    std::printf("Source triangles: %zu\n", info.source_triangles);
    std::printf("Stored triangles: %zu\n", info.stored_triangles);

    model.reset();

    return scene;
}
}

static float dot3(float3 a, float3 b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

static float3 cross3(float3 a, float3 b)
{
    return luisa::make_float3(
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x
    );
}

static float3 norm(float3 a)
{
    return a / std::sqrt(std::max(dot3(a, a), 1.e-30f));
}

struct Camera {
    float3 pos;
    float3 center;

    float radius;
    float yaw = 0.f;
    float pitch = 0.f;

    explicit Camera(const nanite_scene_info &s)
    {
        auto lo = luisa::make_float3(s.bounds_min[0], s.bounds_min[1], s.bounds_min[2]);
        auto hi = luisa::make_float3(s.bounds_max[0], s.bounds_max[1], s.bounds_max[2]);
        center = (lo + hi) * .5f;

        radius = std::max(
            std::sqrt(dot3(hi-lo, hi-lo)) * .5f,
            .01f
        );

        pos = center + luisa::make_float3(
            0.f, radius * .1f, radius * 1.6f
        );

        pitch = -std::atan2(.1f, 1.6f);
    }

    float3 forward() const
    {
        return luisa::make_float3(
            std::sin(yaw) * std::cos(pitch),
            std::sin(pitch),
            -std::cos(yaw) * std::cos(pitch)
        );
    }

    float3 right() const
    {
        return norm(cross3(
            forward(),
            luisa::make_float3(0.f, 1.f, 0.f)
        ));
    }

    void update()
    {
        auto &io = ImGui::GetIO();

        if (ImGui::IsMouseDown(ImGuiMouseButton_Right))
        {
            yaw += io.MouseDelta.x * .004f;

            pitch = std::clamp(
                pitch - io.MouseDelta.y * .004f,
                -1.55f, 1.55f
            );
        }

        if (io.WantTextInput)
            return;

        float speed = radius * .35f *
            std::clamp(io.DeltaTime, 0.f, .1f) *
            (io.KeyShift ? 4.f : 1.f);

        if (ImGui::IsKeyDown(ImGuiKey_W)) pos += forward()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_S)) pos -= forward()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_D)) pos += right()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_A)) pos -= right()*speed;

        if (ImGui::IsKeyDown(ImGuiKey_Space)) pos.y += speed;
        if (ImGui::IsKeyDown(ImGuiKey_LeftCtrl)) pos.y -= speed;
    }

    nanite_camera view() const
    {
        auto f = forward();
        auto r = right();
        auto u = cross3(r, f);
        return {{pos.x, pos.y, pos.z}, {f.x, f.y, f.z}, {r.x, r.y, r.z}, {u.x, u.y, u.z},
                std::max(radius * .00005f, .0001f), .577350269f};
    }
};

int main(int, char **argv)
{
    try
    {
        auto scene = model::load_scene("../sponza.glb");
        nanite_scene_info info{};
        model::check(nanite_get_scene_info(scene.get(), &info));

        init::luisa(argv);
        init::imgui();

        Camera camera(info);
        auto config = nanite_default_config();
        std::unique_ptr<nanite_renderer, decltype(&nanite_destroy)> nanite(
            nanite_create(scene.get(), &init::GPU, &init::STREAM, &config), nanite_destroy
        );
        model::check(bool(nanite));
        scene.reset();

        auto buffers = nanite_get_buffers(nanite.get());
        auto &ids = *static_cast<lcompute::Buffer<uint> *>(buffers.id);
        auto &cluster_info = *static_cast<lcompute::Buffer<luisa::uint4> *>(buffers.cluster_info);
        auto &colors = *static_cast<lcompute::Buffer<luisa::float4> *>(buffers.colors);

        SHADERS[1] = init::shader("Geometry", [&](lcompute::ImageFloat image) {
            using namespace lcompute;

            UInt2 xy = dispatch_id().xy();

            UInt id = ids->read(
                xy.y * buffers.width + xy.x
            );

            Float4 color = make_float4(.025f, .025f, .025f, 1.f);

            if_(id != NANITE_INVALID_ID, [&] {
                UInt cluster = id / NANITE_CLUSTER_TRIANGLES;

                UInt inst = cluster_info->read(cluster).y;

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

            camera.update();
            auto view = camera.view();
            model::check(nanite_render(nanite.get(), &view));

            renderer::luisa(SHADERS[0]);
            renderer::imgui();

            init::WINDOW->render_frame();

            if (++frame % 4u == 0u)
                model::check(nanite_service(nanite.get()));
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
