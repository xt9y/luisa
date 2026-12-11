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
        float metallic{};
        float roughness{1.0f};
        std::array<float, 3> emission{0.f, 0.f, 0.f};
    };

    struct Mesh
    {
        std::vector<float> positions;
        std::vector<float> normals;
        std::vector<float> uvs;
        std::vector<float> colors;
        std::vector<uint32_t> indices;
        uint32_t material_id{UINT32_MAX};
        std::vector<uint32_t> surface_charts;
        uint32_t chart_count{};
    };

    struct Instance
    {
        uint32_t mesh_id{};
        std::array<float, 16> transform{};
        float chunk_size{64.0f};
        uint32_t domain_base{};
    };

    struct Data
    {
        std::vector<Material> materials;
        std::vector<Mesh> meshes;
        std::vector<Instance> instances;
    };
}
