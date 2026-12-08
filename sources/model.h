#pragma once
#include "sources/init.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <cstdint>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <luisa/luisa-compute.h>
#define CGLTF_IMPLEMENTATION
#include <cgltf/cgltf.h>
#undef CGLTF_IMPLEMENTATION
#define NANITE_IMPLEMENTATION
#include <nanite.h>
#undef NANITE_IMPLEMENTATION

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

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

        if (cgltf_parse_file(&options, path, &raw) != cgltf_result_success) 
            throw std::runtime_error("GLB parsing failed");

        GLB scene(raw, cgltf_free);

        if (scene->buffers_count != 1 || scene->buffers[0].uri != nullptr || scene->bin == nullptr)
            throw std::runtime_error("Expected embedded GLB buffer");

        if (cgltf_load_buffers(&options, scene.get(), nullptr) != cgltf_result_success)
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
        if (a->count != n || cgltf_num_components(a->type) != components 
            || (a->buffer_view && a->buffer_view->has_meshopt_compression) 
            || n > std::numeric_limits<size_t>::max() / components)
            throw std::runtime_error("Unsupported GLB attribute");

        std::vector<float> data(n * components);

        if (cgltf_accessor_unpack_floats(a, data.data(), data.size()) != data.size())
            throw std::runtime_error("Attribute unpack failed");

        return data;
    }

    static uint add_mesh(nanite_scene *scene, const cgltf_data &model, const cgltf_primitive &p)
    {
        auto *pos = cgltf_find_accessor(&p, cgltf_attribute_type_position, 0);

        if (!pos 
            || !pos->count 
            || pos->type != cgltf_type_vec3 
            || p.has_draco_mesh_compression 
            || p.targets_count 
            || (p.indices && p.indices->buffer_view && p.indices->buffer_view->has_meshopt_compression))
            throw std::runtime_error("Unsupported GLB primitive");

        auto positions = unpack(pos, pos->count, 3);
        auto normals = unpack(cgltf_find_accessor(&p, cgltf_attribute_type_normal, 0), pos->count, 3);
        auto uvs = unpack(cgltf_find_accessor(&p, cgltf_attribute_type_texcoord, 0), pos->count, 2);
        std::vector<uint32_t> indices;

        if (p.indices) 
        {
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
        {
            std::copy_n(p.material->pbr_metallic_roughness.base_color_factor, 3, mesh.base_color);
        }

        uint id = nanite_add_mesh(scene, &mesh);
        check(id != NANITE_INVALID_ID);
        return id;
    }

    template<typename F>
    static void visit_scene_nodes(const cgltf_data &model, F &&visitor)
    {
        auto visit = [&](auto &&self, const cgltf_node *node) -> void {
            visitor(node);
            for (size_t i = 0; i < node->children_count; ++i)
                self(self, node->children[i]);
        };

        auto *active = model.scene ? model.scene :
            (model.scenes_count ? model.scenes : nullptr);

        if (active) {
            for (size_t i = 0; i < active->nodes_count; ++i)
                visit(visit, active->nodes[i]);
        } else {
            for (size_t i = 0; i < model.nodes_count; ++i)
                if (!model.nodes[i].parent)
                    visit(visit, &model.nodes[i]);
        }
    }

    static const cgltf_accessor *instance_attribute(
        const cgltf_node &node, const char *name)
    {
        if (!node.has_mesh_gpu_instancing) return nullptr;

        for (size_t i = 0; i < node.mesh_gpu_instancing.attributes_count; ++i) {
            const auto &attribute = node.mesh_gpu_instancing.attributes[i];
            if (attribute.name && std::strcmp(attribute.name, name) == 0)
                return attribute.data;
        }
        return nullptr;
    }

    static size_t instance_count(const cgltf_node &node)
    {
        if (!node.has_mesh_gpu_instancing) return 1;

        size_t count = 0;
        bool have_count = false;
        for (size_t i = 0; i < node.mesh_gpu_instancing.attributes_count; ++i) {
            const auto &attribute = node.mesh_gpu_instancing.attributes[i];
            if (!attribute.name || !attribute.data)
                throw std::runtime_error("Invalid EXT_mesh_gpu_instancing attribute");

            if (std::strcmp(attribute.name, "TRANSLATION") != 0 &&
                std::strcmp(attribute.name, "ROTATION") != 0 &&
                std::strcmp(attribute.name, "SCALE") != 0)
                throw std::runtime_error(
                    "Unsupported EXT_mesh_gpu_instancing attribute");

            if (have_count && attribute.data->count != count)
                throw std::runtime_error(
                    "EXT_mesh_gpu_instancing attribute counts do not match");
            count = attribute.data->count;
            have_count = true;
        }

        if (!node.mesh_gpu_instancing.attributes_count)
            throw std::runtime_error(
                "EXT_mesh_gpu_instancing has no transform attributes");
        return count;
    }

    static uint64_t mesh_triangle_count(const cgltf_mesh &mesh)
    {
        uint64_t triangles = 0;
        for (size_t i = 0; i < mesh.primitives_count; ++i) {
            const auto &primitive = mesh.primitives[i];
            if (primitive.type != cgltf_primitive_type_triangles) continue;

            auto *positions = cgltf_find_accessor(
                &primitive, cgltf_attribute_type_position, 0);
            uint64_t count = primitive.indices ? primitive.indices->count :
                (positions ? positions->count : 0);
            triangles += count / 3;
        }
        return triangles;
    }

    static void check_scene_size(const cgltf_data &model)
    {
        constexpr uint64_t max_instances = 20'000'000;
        constexpr uint64_t max_unique_triangles = 50'000'000;
        constexpr uint64_t max_value = std::numeric_limits<uint64_t>::max();

        uint64_t instances = 0;
        uint64_t unique_triangles = 0;
        std::vector<uint8_t> counted_meshes(model.meshes_count, 0u);
        visit_scene_nodes(model, [&](const cgltf_node *node) {
            if (node->skin)
                throw std::runtime_error(
                    "Nanite import does not support skinned nodes");
            if (!node->mesh) return;

            uint64_t count = instance_count(*node);
            instances = count > max_value - instances ? max_value : instances + count;
            size_t mesh_id = size_t(node->mesh - model.meshes);
            if (!counted_meshes[mesh_id]) {
                uint64_t mesh_triangles = mesh_triangle_count(*node->mesh);
                unique_triangles = mesh_triangles > max_value - unique_triangles
                    ? max_value : unique_triangles + mesh_triangles;
                counted_meshes[mesh_id] = 1u;
            }
        });

        if (instances > max_instances || unique_triangles > max_unique_triangles) {
            throw std::runtime_error(
                "GLB exceeds the shared Nanite import limits: " +
                std::to_string(instances) + " placements and " +
                std::to_string(unique_triangles) + " unique source triangles "
                "(limits: " + std::to_string(max_instances) +
                " placements and " + std::to_string(max_unique_triangles) +
                " unique source triangles).");
        }
    }

    static Scene build(const cgltf_data &model)
    {
        check_scene_size(model);

        Scene scene(nanite_scene_create(), nanite_scene_destroy);
        check(bool(scene));
        std::vector<std::vector<uint>> ids(model.meshes_count);
        for (size_t i = 0; i < model.meshes_count; ++i)
            ids[i].resize(model.meshes[i].primitives_count, NANITE_INVALID_ID);

        visit_scene_nodes(model, [&](const cgltf_node *node) {
            if (!node->mesh) return;

            float world[16];
            cgltf_node_transform_world(node, world);
            auto &mesh_ids = ids[node->mesh - model.meshes];

            auto add_transformed_mesh = [&](const float *transform) {
                for (size_t j = 0; j < node->mesh->primitives_count; ++j) {
                    const auto &primitive = node->mesh->primitives[j];
                    if (primitive.type != cgltf_primitive_type_triangles) continue;

                    uint &id = mesh_ids[j];
                    if (id == NANITE_INVALID_ID)
                        id = add_mesh(scene.get(), model, primitive);
                    check(nanite_add_spatial_instance(
                        scene.get(), id, transform, 64.f));
                }
            };

            if (!node->has_mesh_gpu_instancing) {
                add_transformed_mesh(world);
                return;
            }

            size_t count = instance_count(*node);
            auto *translation_accessor = instance_attribute(*node, "TRANSLATION");
            auto *rotation_accessor = instance_attribute(*node, "ROTATION");
            auto *scale_accessor = instance_attribute(*node, "SCALE");
            auto translations = unpack(translation_accessor, count, 3);
            auto rotations = unpack(rotation_accessor, count, 4);
            auto scales = unpack(scale_accessor, count, 3);

            cgltf_node instance{};
            instance.rotation[3] = 1.f;
            instance.scale[0] = instance.scale[1] = instance.scale[2] = 1.f;

            for (size_t i = 0; i < count; ++i) {
                if (translation_accessor)
                    std::copy_n(translations.data() + i * 3, 3,
                                instance.translation);
                if (rotation_accessor)
                    std::copy_n(rotations.data() + i * 4, 4,
                                instance.rotation);
                if (scale_accessor)
                    std::copy_n(scales.data() + i * 3, 3,
                                instance.scale);

                float local[16];
                float transform[16];
                cgltf_node_transform_local(&instance, local);
                for (size_t column = 0; column < 4; ++column) {
                    for (size_t row = 0; row < 4; ++row) {
                        transform[column * 4 + row] = 0.f;
                        for (size_t k = 0; k < 4; ++k)
                            transform[column * 4 + row] +=
                                world[k * 4 + row] * local[column * 4 + k];
                    }
                }
                add_transformed_mesh(transform);
            }
        });
        return scene;
    }

    static Scene load_scene(const char *path)
    {
        auto model = load(path);
        return build(*model);
    }
}
