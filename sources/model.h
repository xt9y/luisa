#pragma once
#include "sources/scene.h"
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#define NANITE_IMPLEMENTATION
#include <nanite.h>
#undef NANITE_IMPLEMENTATION
#define OPENUSD_IMPLEMENTATION
#include <openusd.h>
#undef OPENUSD_IMPLEMENTATION

namespace model {
using Scene = std::unique_ptr<nanite_scene, decltype(&nanite_scene_destroy)>;
inline void check(bool ok) {
    if (!ok) throw std::runtime_error(nanite_error());
}
inline Scene load_scene(const char *path) {
    Scene result(nanite_scene_create_resident(), nanite_scene_destroy);
    check(bool(result));
    std::vector<uint32_t> meshes, assemblies;
    // Synchronous import callbacks release raw mesh arrays immediately.
    // The full model must be prepared before the renderer is created.
    openusd::stream_scene_hierarchical(path,
        [&](uint32_t id, scene::Mesh &&source, const scene::Material &material) {
            if (id != meshes.size()) throw std::runtime_error("Invalid mesh ID");
            nanite_mesh mesh{};
            mesh.vertex_count = source.positions.size()/3u;
            mesh.positions = source.positions.data();
            mesh.normals = source.normals.empty()?nullptr:source.normals.data();
            mesh.uvs = source.uvs.empty()?nullptr:source.uvs.data();
            mesh.index_count = source.indices.size();
            mesh.indices = source.indices.empty()?nullptr:source.indices.data();
            mesh.material_id = source.material_id;
            std::copy(material.base_color.begin(),material.base_color.end(),mesh.base_color);
            auto cooked = nanite_add_mesh(result.get(),&mesh);
            check(cooked != NANITE_INVALID_ID);
            meshes.push_back(cooked);
        }, [&](uint32_t id, const std::array<float,12> &m) {
            check(nanite_add_resident_instance(result.get(),meshes.at(id),m.data()));
        }, [&](uint32_t id, std::vector<openusd::AssemblyPart> &&source) {
            if (id != assemblies.size()) throw std::runtime_error("Invalid assembly ID");
            std::vector<nanite_assembly_part> parts(source.size());
            for (size_t i=0;i<source.size();++i) {
                parts[i].mesh_id=meshes.at(source[i].mesh_id);
                std::copy(source[i].transform.begin(),source[i].transform.end(),parts[i].transform);
            }
            auto cooked=nanite_add_assembly(result.get(),parts.data(),parts.size());
            check(cooked!=NANITE_INVALID_ID);
            assemblies.push_back(cooked);
        }, [&](uint32_t id, const std::array<float,12> &m) {
            check(nanite_add_resident_assembly_instance(result.get(),assemblies.at(id),m.data()));
        });
    check(nanite_prepare_scene(result.get()));
    return result;
}
}
