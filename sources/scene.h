#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace scene
{
    struct Material
    {
        std::string name;
        std::array<float, 4> base_color{0.7f, 0.7f, 0.7f, 1.0f};
        std::array<float, 3> emission{};
        std::string albedo_path;
        bool authored_color = false, albedo_srgb = true;
        float metallic{};
        float roughness{1.0f};
    };

    struct Mesh
    {
        std::vector<float> positions;
        std::vector<float> normals;
        std::vector<float> uvs;
        std::vector<float> colors;
        std::vector<uint32_t> indices;
        uint32_t material_id{UINT32_MAX};
    };

    struct Instance
    {
        uint32_t mesh_id{};
        // Row-major 3x4 affine transform. USD transforms are affine, and the
        // bottom row of a 4x4 matrix is always (0, 0, 0, 1).
        std::array<float, 12> transform{};
    };

    struct Data
    {
        std::vector<Material> materials;
        std::vector<Mesh> meshes;
        std::vector<Instance> instances;
        float chunk_size{8.0f};
    };
}
