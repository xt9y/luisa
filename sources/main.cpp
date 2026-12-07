#include "luisa/core/basic_types.h"
#include "luisa/dsl/builtin.h"
#include "luisa/dsl/resource.h"
#include "sources/init.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <cstdio>
#include <exception>

#define CGLTF_IMPLEMENTATION
#include "cgltf/cgltf.h"
#include <chrono>
#include <memory>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <meshoptimizer.h>
#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer/demo/clusterlod.h"
#include <vector>
#include <algorithm>
#include <numeric>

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


namespace geometry
{

    struct Cluster {
        clodBounds bounds;
        int refined;

        uint32_t index_offset;
        uint32_t index_count;
    };

    struct Group {
        clodGroup data;

        uint32_t cluster_offset;
        uint32_t cluster_count;
    };

    struct Mesh {
        std::vector<float> positions;
        std::vector<uint32_t> indices;

        std::vector<Cluster> clusters;
        std::vector<Group> groups;
        std::vector<clodNode> hierarchy;

        size_t levels = 0;
    };

    struct Scene {
        std::vector<Mesh> meshes;
    };    

    static cgltf_result map(const cgltf_memory_options *, const cgltf_file_options *, const char *path, cgltf_size *size, void **data)
    {
#ifdef _WIN32
        HANDLE file = CreateFileA(
            path, GENERIC_READ, FILE_SHARE_READ,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
        );

        if (file == INVALID_HANDLE_VALUE) return cgltf_result_file_not_found;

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

        if (!mapping) return cgltf_result_io_error;

        *data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);

        if (!*data) return cgltf_result_io_error;
#else
        int fd = open(path, O_RDONLY);
        if (fd < 0) return cgltf_result_file_not_found;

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
        if (*data == MAP_FAILED) return cgltf_result_io_error;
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
        if (cgltf_parse_file(&options, path, &raw) != cgltf_result_success) throw std::runtime_error("GLB parsing failed");

        GLB scene(raw, cgltf_free);

        if (scene->buffers_count != 1 || scene->buffers[0].uri != nullptr || scene->bin == nullptr) throw std::runtime_error("Expected embedded GLB buffer");
        if (cgltf_load_buffers(&options, scene.get(), nullptr) != cgltf_result_success) throw std::runtime_error("GLB buffer loading failed");

        return scene;
    }

    static Mesh cluster(const cgltf_primitive &primitive)
    {
        Mesh result;

        const auto *position = cgltf_find_accessor(
            &primitive, cgltf_attribute_type_position, 0
        );

        if (!position || position->type != cgltf_type_vec3 || position->count == 0) throw std::runtime_error("Invalid positions");
        if (primitive.has_draco_mesh_compression || (position->buffer_view && position->buffer_view->has_meshopt_compression) || (primitive.indices && primitive.indices->buffer_view && primitive.indices->buffer_view->has_meshopt_compression)) throw std::runtime_error("Unsupported compressed geometry");

        result.positions.resize(position->count * 3);

        if (cgltf_accessor_unpack_floats(position, result.positions.data(), result.positions.size()) != result.positions.size()) throw std::runtime_error("Position unpacking failed");

        std::vector<uint32_t> indices;

        if (primitive.indices)
        {
            indices.resize(primitive.indices->count);
            if (cgltf_accessor_unpack_indices(primitive.indices, indices.data(), sizeof(uint32_t), indices.size()) != indices.size()) throw std::runtime_error("Index unpacking failed");
        }
        else
        {
            indices.resize(position->count);
            std::iota(indices.begin(), indices.end(), 0u);
        }

        if (indices.empty() || indices.size() % 3 != 0 || *std::max_element(indices.begin(), indices.end()) >= position->count) throw std::runtime_error("Invalid triangle indices");

        clodMesh mesh{};
        mesh.indices = indices.data();
        mesh.index_count = indices.size();
        mesh.vertex_count = position->count;
        mesh.vertex_positions = result.positions.data();
        mesh.vertex_positions_stride = sizeof(float) * 3;

        auto config = clodDefaultConfig(128);
        config.simplify_permissive = false;
        config.simplify_fallback_sloppy = false;

        clodBuild(config, mesh, [&](clodGroup group, const clodCluster *clusters, size_t count) 
        {
            int id = static_cast<int>(result.groups.size());
            
            result.groups.push_back(Group{
                .data = group,
                .cluster_offset = uint32_t(result.clusters.size()),
                .cluster_count = uint32_t(count)
            });

            result.levels = std::max(
                result.levels, size_t(group.depth + 1)
            );

            for (size_t i = 0; i < count; ++i)
            {
                const auto &c = clusters[i];

                result.clusters.push_back(Cluster{
                    .bounds = c.bounds,
                    .refined = c.refined,
                    .index_offset = uint32_t(result.indices.size()),
                    .index_count = uint32_t(c.index_count)
                });

                result.indices.insert(
                    result.indices.end(),
                    c.indices,
                    c.indices + c.index_count
                );
            }

            return id;
        });

        std::vector<clodGroup> groups;
        groups.reserve(result.groups.size());

        for (const auto &group : result.groups) groups.push_back(group.data);

        if (!groups.empty())
        {
            result.hierarchy.resize(
                clodBuildHierarchyBound(groups.size(), 4, result.levels)
            );

            size_t count = clodBuildHierarchy(
                result.hierarchy.data(),
                groups.data(),
                groups.size(),
                4,
                result.levels
            );

            result.hierarchy.resize(count);
        }

        return result;
    }

    static Scene build(const cgltf_data &model)
    {
        Scene scene;

        for (size_t i = 0; i < model.meshes_count; ++i)
        {
            const auto &mesh = model.meshes[i];
            for (size_t j = 0; j < mesh.primitives_count; ++j)
            {
                const auto &primitive = mesh.primitives[j];
                if (primitive.type != cgltf_primitive_type_triangles) continue;
                scene.meshes.push_back(cluster(primitive));
            }
        }

        return scene;
    }
}

int main(int, char **argv)
{
    try
    {
        {
            auto start = std::chrono::steady_clock::now();
            auto model = geometry::load("../sponza.glb");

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

            auto scene = geometry::build(*model);

            double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin
            ).count();

            size_t clusters = 0;
            size_t groups = 0;
            size_t nodes = 0;
            size_t levels = 0;
            triangles = 0;

            for (const auto &mesh : scene.meshes)
            {
                clusters += mesh.clusters.size();
                groups += mesh.groups.size();
                nodes += mesh.hierarchy.size();
                levels = std::max(levels, mesh.levels);
                triangles += mesh.indices.size() / 3;
            }

            std::printf("Nanite build:    %.3f ms\n", elapsed);
            std::printf("Clusters:        %zu\n", clusters);
            std::printf("Cluster groups:  %zu\n", groups);
            std::printf("Hierarchy nodes: %zu\n", nodes);
            std::printf("Max levels:      %zu\n", levels);
            std::printf("Total triangles: %zu\n", triangles);
        }
        init::luisa(argv);
        init::imgui();

        SHADERS[1] = init::shader("shader1", [](luisa::compute::ImageFloat image) {
            auto uv =
                luisa::compute::make_float2(luisa::compute::dispatch_id().xy()) /
                luisa::compute::make_float2(luisa::compute::dispatch_size().xy());

            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(uv.x, uv.y, 0.2f, 1.f)
            );
        });

        SHADERS[2] = init::shader("shader2", [](luisa::compute::ImageFloat image) {
            auto uv =
                luisa::compute::make_float2(luisa::compute::dispatch_id().xy()) /
                luisa::compute::make_float2(luisa::compute::dispatch_size().xy());

            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(0.2f, uv.x, uv.y, 1.f)
            );
        });

        SHADERS[0] = init::shader(nullptr, [](luisa::compute::ImageFloat image){
            image.write(
                luisa::compute::dispatch_id().xy(), 
                luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f)
            );
        });

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            renderer::luisa(SHADERS[0]);
            renderer::imgui();

            init::WINDOW->render_frame();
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
