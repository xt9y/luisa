#pragma once

#ifndef __cplusplus
#error openusd.h requires C++20
#endif

#include "sources/scene.h"
#include "sources/world_chunks.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <utility>

namespace openusd
{
using MeshReceiver = std::function<void(
    uint32_t, scene::Mesh &&, const scene::Material &)>;
using InstanceReceiver = std::function<void(
    uint32_t, const std::array<float, 12> &)>;
struct AssemblyPart {
    uint32_t mesh_id;
    std::array<float, 12> transform;
};
using AssemblyReceiver = std::function<void(
    uint32_t, std::vector<AssemblyPart> &&)>;
using AssemblyInstanceReceiver = std::function<void(
    uint32_t, const std::array<float, 12> &)>;

scene::Data load_scene(const char *path);
void stream_scene(const char *path, const MeshReceiver &mesh_receiver,
                  const InstanceReceiver &instance_receiver);
void stream_scene_hierarchical(
    const char *path, const MeshReceiver &mesh_receiver,
    const InstanceReceiver &instance_receiver,
    const AssemblyReceiver &assembly_receiver,
    const AssemblyInstanceReceiver &assembly_instance_receiver);
// Horizontal world-space region; bounds are tested conservatively so
// objects intersecting the boundary are retained in their entirety.
struct PlacementBounds;
struct Region {
    std::array<double, 3> center{};
    double radius{};
    bool square{};
    bool vertical{};
    std::function<bool(const PlacementBounds &)> cell_filter;
};
// Conservative horizontal world bounds of one complete placement. Invalid
// bounds are deliberately retained, rather than silently dropping geometry.
struct PlacementBounds {
    double min_x{}, min_z{}, max_x{}, max_z{};
    bool valid{};
    double min_y{}, max_y{};
    bool vertical{};
};
inline bool intersects(const Region &region, const PlacementBounds &b)
{
    if (!(region.radius > 0.f) || !b.valid) return true;
    const double dx = std::max({b.min_x - region.center[0],
        double(region.center[0]) - b.max_x, 0.0});
    const double dz = std::max({b.min_z - region.center[2],
        double(region.center[2]) - b.max_z, 0.0});
    const double dy=region.vertical && b.vertical ?
        std::max({b.min_y-region.center[1],region.center[1]-b.max_y,0.}) : 0.;
    const bool hit=region.square ? dx<=region.radius && dy<=region.radius && dz<=region.radius
        : dx*dx+dy*dy+dz*dz<=region.radius*region.radius;
    return hit && (!region.cell_filter || region.cell_filter(b));
}
using BoundsReceiver = std::function<void(const PlacementBounds &)>;
struct ImportObserver {
    // done/total are actual source groups, not elapsed-time estimates.
    std::function<void(const char *, uint64_t, uint64_t, uint64_t, uint64_t)> progress;
    // phase 0: discovered, 1: compiled, 2: no geometry, 3: estimated owner cell.
    std::function<void(double, double, unsigned)> placement;
};
class RegionalReader {
    struct Impl;
    std::shared_ptr<Impl> _impl;
public:
    explicit RegionalReader(const char *path);
    std::array<float, 3> suggest_start() const;
    PlacementBounds world_bounds() const;
    void release_stage();
    // Load only payloads whose conservative bounds can intersect this region.
    // Unknown bounds and prototype dependencies are always included.
    uint64_t prepare_region(const Region &region,
                            const std::function<void()> &checkpoint = {});
    void stream(const Region &region, const MeshReceiver &mesh_receiver,
                const InstanceReceiver &instance_receiver,
                const AssemblyReceiver &assembly_receiver,
                const AssemblyInstanceReceiver &assembly_instance_receiver,
                const BoundsReceiver &bounds_receiver = {},
                const Region *exclude = nullptr,
                const std::function<void()> &checkpoint = {},
                const ImportObserver *observer = nullptr);
};
void register_plugins(const char *executable);
}

#if defined(OPENUSD_IMPLEMENTATION) && !defined(OPENUSD_IMPLEMENTATION_INCLUDED)
#define OPENUSD_IMPLEMENTATION_INCLUDED

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/range3d.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/plug/registry.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/bboxCache.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include "OpenUSD/pxr/usd/usdGeom/samplingUtils.h"
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>


PXR_NAMESPACE_USING_DIRECTIVE

namespace openusd
{
    namespace detail
    {
        constexpr uint32_t no_attribute = std::numeric_limits<uint32_t>::max();

        static FILE *debug_usd_stats_file() noexcept
        {
            static FILE *file = [] {
                const char *path = std::getenv("NANITE_DEBUG_USD_STATS");
                if (!path || !*path) return static_cast<FILE *>(nullptr);
                FILE *output = std::fopen(path, "w");
                if (output)
                    std::fprintf(output,
                        "instancer,prototype_index,prototype_path,"
                        "active_point_instances,mesh_prims,mesh_assets,"
                        "expanded_mesh_instances\n");
                return output;
            }();
            return file;
        }

        struct Vec2
        {
            double x, y;
        };

        struct VertexKey
        {
            uint32_t point, normal, uv, color;
            bool operator==(const VertexKey &) const = default;
        };

        struct VertexKeyHash
        {
            size_t operator()(const VertexKey &v) const noexcept
            {
                size_t h = v.point;
                h = (h * 16777619u) ^ v.normal;
                h = (h * 16777619u) ^ v.uv;
                h = (h * 16777619u) ^ v.color;
                return h;
            }
        };

        struct MeshBuilder
        {
            scene::Mesh mesh;
            std::unordered_map<VertexKey, uint32_t, VertexKeyHash> vertices;
        };

        static uint32_t attribute_index(
            const TfToken &interpolation, uint32_t face, uint32_t point,
            uint32_t face_vertex)
        {
            if (interpolation == UsdGeomTokens->constant) return 0u;
            if (interpolation == UsdGeomTokens->uniform) return face;
            if (interpolation == UsdGeomTokens->vertex ||
                interpolation == UsdGeomTokens->varying) return point;
            if (interpolation == UsdGeomTokens->faceVarying) return face_vertex;
            throw std::runtime_error(
                "USD mesh uses an unsupported attribute interpolation: " +
                interpolation.GetString());
        }

        static std::vector<std::array<uint32_t, 3>> triangulate_polygon(
            const VtVec3fArray &points, const VtIntArray &face_vertices,
            uint32_t begin, uint32_t count)
        {
            if (count < 3u)
                throw std::runtime_error("USD mesh contains a face with fewer than three vertices");

            // Some authored faces contain repeated consecutive points, which
            // create zero-length edges. Keep one original face-corner index
            // for each position before ear clipping; this preserves the
            // remaining face-varying attribute indices.
            std::vector<uint32_t> corners;
            corners.reserve(count);
            auto same_position = [&](uint32_t a, uint32_t b) {
                const int ia = face_vertices[begin + a];
                const int ib = face_vertices[begin + b];
                if (ia < 0 || static_cast<size_t>(ia) >= points.size() ||
                    ib < 0 || static_cast<size_t>(ib) >= points.size())
                    throw std::runtime_error("USD mesh face point index is out of range");
                const auto &pa = points[ia];
                const auto &pb = points[ib];
                return pa[0] == pb[0] && pa[1] == pb[1] && pa[2] == pb[2];
            };
            for (uint32_t i = 0; i < count; ++i)
                if (corners.empty() || !same_position(corners.back(), i))
                    corners.push_back(i);
            if (corners.size() > 1u &&
                same_position(corners.front(), corners.back()))
                corners.pop_back();
            if (corners.size() < 3u) return {};

            const uint32_t polygon_count = static_cast<uint32_t>(corners.size());
            std::vector<std::array<uint32_t, 3>> result;
            result.reserve(polygon_count - 2u);
            if (polygon_count == 3u)
            {
                result.push_back({begin + corners[0], begin + corners[1],
                                  begin + corners[2]});
                return result;
            }

            const auto &originPoint = points[face_vertices[begin + corners[0]]];
            double minX = originPoint[0], maxX = originPoint[0];
            double minY = originPoint[1], maxY = originPoint[1];
            double minZ = originPoint[2], maxZ = originPoint[2];
            for (uint32_t i = 1; i < polygon_count; ++i)
            {
                const auto &p = points[face_vertices[begin + corners[i]]];
                minX = std::min(minX, double(p[0])); maxX = std::max(maxX, double(p[0]));
                minY = std::min(minY, double(p[1])); maxY = std::max(maxY, double(p[1]));
                minZ = std::min(minZ, double(p[2])); maxZ = std::max(maxZ, double(p[2]));
            }
            const double spatialScale = std::max({maxX - minX, maxY - minY,
                                                   maxZ - minZ});
            const double normalEpsilon = spatialScale * spatialScale * 1.e-12;

            // Sum triangle cross products relative to a local origin. This
            // avoids cancellation from large world coordinates on tiny faces.
            GfVec3d normal(0.0);
            for (uint32_t i = 1; i + 1u < polygon_count; ++i)
            {
                const auto &a = points[face_vertices[begin + corners[i]]];
                const auto &b = points[face_vertices[begin + corners[i + 1u]]];
                const double ax = double(a[0]) - originPoint[0];
                const double ay = double(a[1]) - originPoint[1];
                const double az = double(a[2]) - originPoint[2];
                const double bx = double(b[0]) - originPoint[0];
                const double by = double(b[1]) - originPoint[1];
                const double bz = double(b[2]) - originPoint[2];
                normal[0] += ay * bz - az * by;
                normal[1] += az * bx - ax * bz;
                normal[2] += ax * by - ay * bx;
            }
            int dropAxis = 0;
            if (std::abs(normal[1]) > std::abs(normal[dropAxis])) dropAxis = 1;
            if (std::abs(normal[2]) > std::abs(normal[dropAxis])) dropAxis = 2;
            if (std::abs(normal[dropAxis]) < normalEpsilon)
                throw std::runtime_error("USD mesh contains a degenerate polygon");

            auto project = [&](int axis) {
                std::vector<Vec2> result(polygon_count);
                for (uint32_t i = 0; i < polygon_count; ++i)
                {
                    const auto &p = points[face_vertices[begin + corners[i]]];
                    if (axis == 0) result[i] = {p[1], p[2]};
                    else if (axis == 1) result[i] = {p[0], p[2]};
                    else result[i] = {p[0], p[1]};
                }
                return result;
            };
            auto projected_area = [&](const std::vector<Vec2> &polygon) {
                double area = 0.0;
                const auto &origin = polygon[0];
                for (uint32_t i = 1; i + 1u < polygon_count; ++i)
                {
                    const auto &a = polygon[i];
                    const auto &b = polygon[i + 1u];
                    area += (a.x - origin.x) * (b.y - origin.y) -
                            (b.x - origin.x) * (a.y - origin.y);
                }
                return area;
            };

            // Non-planar authored faces can collapse an edge when projected
            // along the dominant normal axis. Prefer a projection with a
            // non-zero projected edge and valid area in that case.
            std::vector<Vec2> projected = project(dropAxis);
            double area = projected_area(projected);
            double bestArea = 0.0;
            bool foundProjection = false;
            for (int axis = 0; axis < 3; ++axis)
            {
                auto candidate = project(axis);
                bool collapsedEdge = false;
                for (uint32_t i = 0; i < polygon_count; ++i)
                {
                    const auto &a = candidate[i];
                    const auto &b = candidate[(i + 1u) % polygon_count];
                    if (a.x == b.x && a.y == b.y)
                    {
                        collapsedEdge = true;
                        break;
                    }
                }
                const double candidateArea = projected_area(candidate);
                if (!collapsedEdge && std::abs(candidateArea) > std::abs(bestArea))
                {
                    bestArea = candidateArea;
                    projected = std::move(candidate);
                    foundProjection = true;
                }
            }
            if (foundProjection) area = bestArea;

            auto cross = [](Vec2 a, Vec2 b, Vec2 c) {
                return (b.x - a.x) * (c.y - a.y) -
                       (b.y - a.y) * (c.x - a.x);
            };

            double projectedMinX = projected[0].x, projectedMaxX = projected[0].x;
            double projectedMinY = projected[0].y, projectedMaxY = projected[0].y;
            for (const auto &p : projected)
            {
                projectedMinX = std::min(projectedMinX, p.x);
                projectedMaxX = std::max(projectedMaxX, p.x);
                projectedMinY = std::min(projectedMinY, p.y);
                projectedMaxY = std::max(projectedMaxY, p.y);
            }
            const double projectedScale = std::max(projectedMaxX - projectedMinX,
                                                   projectedMaxY - projectedMinY);
            const double areaEpsilon = projectedScale * projectedScale * 1.e-12;
            if (std::abs(area) < areaEpsilon)
                throw std::runtime_error("USD mesh contains a zero-area polygon");
            const double winding = area > 0.0 ? 1.0 : -1.0;

            std::vector<uint32_t> remaining(polygon_count);
            for (uint32_t i = 0; i < polygon_count; ++i) remaining[i] = i;
            auto inside_triangle = [&](Vec2 p, Vec2 a, Vec2 b, Vec2 c) {
                const double ab = winding * cross(a, b, p);
                const double bc = winding * cross(b, c, p);
                const double ca = winding * cross(c, a, p);
                return ab >= -areaEpsilon && bc >= -areaEpsilon &&
                       ca >= -areaEpsilon;
            };

            while (remaining.size() > 3u)
            {
                bool clipped = false;
                for (size_t i = 0; i < remaining.size(); ++i)
                {
                    const uint32_t prev = remaining[(i + remaining.size() - 1u) % remaining.size()];
                    const uint32_t curr = remaining[i];
                    const uint32_t next = remaining[(i + 1u) % remaining.size()];
                    if (winding * cross(projected[prev], projected[curr],
                                        projected[next]) <= areaEpsilon)
                        continue;

                    bool containsVertex = false;
                    for (uint32_t candidate : remaining)
                    {
                        if (candidate == prev || candidate == curr || candidate == next) continue;
                        if (inside_triangle(projected[candidate], projected[prev],
                                            projected[curr], projected[next]))
                        {
                            containsVertex = true;
                            break;
                        }
                    }
                    if (containsVertex) continue;

                    result.push_back({begin + corners[prev], begin + corners[curr],
                                      begin + corners[next]});
                    remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(i));
                    clipped = true;
                    break;
                }
                if (!clipped)
                    throw std::runtime_error(
                        "USD polygon cannot be triangulated (it may be self-intersecting)");
            }
            result.push_back({begin + corners[remaining[0]],
                              begin + corners[remaining[1]],
                              begin + corners[remaining[2]]});
            return result;
        }

        static uint32_t material_id(
            const UsdShadeMaterial &material, scene::Data &data,
            std::unordered_map<std::string, uint32_t> &cache)
        {
            if (!material) return 0u;
            const std::string path = material.GetPath().GetString();
            if (auto found = cache.find(path); found != cache.end()) return found->second;

            scene::Material imported;
            imported.name = material.GetPrim().GetName().GetString();
            imported.source_path = path;
            for (const UsdPrim &child : material.GetPrim().GetChildren())
            {
                UsdShadeShader shader(child);
                if (!shader) continue;
                TfToken shaderId;
                if (!shader.GetIdAttr().Get(&shaderId) ||
                    shaderId != TfToken("UsdPreviewSurface")) continue;

                GfVec3f color;
                auto diffuse = shader.GetInput(TfToken("diffuseColor"));
                if (diffuse && diffuse.Get(&color))
                {
                    imported.base_color[0] = color[0];
                    imported.base_color[1] = color[1];
                    imported.base_color[2] = color[2];
                }
                float opacity = 1.0f;
                auto opacityInput = shader.GetInput(TfToken("opacity"));
                if (opacityInput) opacityInput.Get(&opacity);
                imported.base_color[3] = opacity;
                auto metallic = shader.GetInput(TfToken("metallic"));
                if (metallic) metallic.Get(&imported.metallic);
                auto roughness = shader.GetInput(TfToken("roughness"));
                if (roughness) roughness.Get(&imported.roughness);
                break;
            }

            const uint32_t id = static_cast<uint32_t>(data.materials.size());
            data.materials.emplace_back(std::move(imported));
            cache.emplace(path, id);
            return id;
        }

        static uint32_t append_vertex(
            MeshBuilder &builder, const VertexKey &key,
            const VtVec3fArray &points, const VtVec3fArray &normals,
            const VtVec2fArray &uvs, const VtValue &colors,
            bool color3, bool color4)
        {
            if (auto found = builder.vertices.find(key); found != builder.vertices.end())
                return found->second;

            const uint32_t id = static_cast<uint32_t>(builder.mesh.positions.size() / 3u);
            const auto &position = points[key.point];
            builder.mesh.positions.insert(builder.mesh.positions.end(),
                {position[0], position[1], position[2]});
            if (!normals.empty())
            {
                const auto &normal = normals[key.normal];
                builder.mesh.normals.insert(builder.mesh.normals.end(),
                    {normal[0], normal[1], normal[2]});
            }
            if (!uvs.empty())
            {
                const auto &uv = uvs[key.uv];
                builder.mesh.uvs.insert(builder.mesh.uvs.end(), {uv[0], uv[1]});
            }
            if (color3)
            {
                const auto &values = colors.UncheckedGet<VtVec3fArray>();
                const auto &color = values[key.color];
                builder.mesh.colors.insert(builder.mesh.colors.end(),
                    {color[0], color[1], color[2], 1.0f});
            }
            else if (color4)
            {
                const auto &values = colors.UncheckedGet<VtVec4fArray>();
                const auto &color = values[key.color];
                builder.mesh.colors.insert(builder.mesh.colors.end(),
                    {color[0], color[1], color[2], color[3]});
            }
            builder.vertices.emplace(key, id);
            return id;
        }

        static std::vector<uint32_t> import_mesh(
            const UsdGeomMesh &mesh, scene::Data &data,
            std::unordered_map<std::string, uint32_t> &materials,
            std::unordered_map<std::string, std::vector<uint32_t>> &meshCache)
        {
            const std::string path = mesh.GetPath().GetString();
            if (auto found = meshCache.find(path); found != meshCache.end())
                return found->second;

            TfToken subdivision;
            mesh.GetSubdivisionSchemeAttr().Get(&subdivision);
            if (!subdivision.IsEmpty() && subdivision != UsdGeomTokens->none)
                throw std::runtime_error(
                    "USD subdivision surfaces need to be tessellated before Nanite import: " + path);

            VtVec3fArray points;
            VtIntArray faceCounts, faceVertices;
            if (!mesh.GetPointsAttr().Get(&points, UsdTimeCode::Default()) || points.empty() ||
                !mesh.GetFaceVertexCountsAttr().Get(&faceCounts, UsdTimeCode::Default()) ||
                !mesh.GetFaceVertexIndicesAttr().Get(&faceVertices, UsdTimeCode::Default()))
                throw std::runtime_error("USD mesh is missing points or topology: " + path);

            size_t cornerCount = 0u;
            for (int count : faceCounts)
            {
                if (count < 3) throw std::runtime_error("USD mesh face has fewer than three corners: " + path);
                cornerCount += static_cast<size_t>(count);
            }
            if (cornerCount != faceVertices.size())
                throw std::runtime_error("USD mesh face topology has mismatched counts: " + path);

            VtIntArray holeIndices;
            mesh.GetHoleIndicesAttr().Get(&holeIndices, UsdTimeCode::Default());
            std::unordered_set<uint32_t> holes;
            for (int hole : holeIndices)
            {
                if (hole < 0 || static_cast<size_t>(hole) >= faceCounts.size())
                    throw std::runtime_error("USD mesh hole index is out of range: " + path);
                holes.insert(static_cast<uint32_t>(hole));
            }

            VtVec3fArray normals;
            mesh.GetNormalsAttr().Get(&normals, UsdTimeCode::Default());
            const TfToken normalInterpolation = mesh.GetNormalsInterpolation();
            UsdGeomPrimvarsAPI primvars(mesh.GetPrim());
            UsdGeomPrimvar st = primvars.GetPrimvar(TfToken("st"));
            UsdGeomPrimvar displayColor = primvars.GetPrimvar(TfToken("displayColor"));
            VtVec2fArray uvs;
            if (st && !st.ComputeFlattened(&uvs, UsdTimeCode::Default()))
                throw std::runtime_error("Could not flatten USD st primvar: " + path);

            VtValue colors;
            bool color3 = false, color4 = false;
            if (displayColor)
                displayColor.ComputeFlattened(&colors, UsdTimeCode::Default());
            if (colors.IsHolding<VtVec3fArray>()) color3 = true;
            else if (colors.IsHolding<VtVec4fArray>()) color4 = true;
            else if (!colors.IsEmpty())
                throw std::runtime_error("USD displayColor must contain float3 or float4 values: " + path);

            uint32_t defaultMaterial = material_id(
                UsdShadeMaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial(),
                data, materials);
            std::vector<uint32_t> faceMaterials(faceCounts.size(), defaultMaterial);
            std::vector<uint8_t> assigned(faceCounts.size(), 0u);
            for (const UsdPrim &child : mesh.GetPrim().GetChildren())
            {
                UsdGeomSubset subset(child);
                if (!subset) continue;
                TfToken family, elementType;
                subset.GetFamilyNameAttr().Get(&family);
                subset.GetElementTypeAttr().Get(&elementType);
                if (family != UsdShadeTokens->materialBind || elementType != UsdGeomTokens->face)
                    continue;
                const uint32_t subsetMaterial = material_id(
                    UsdShadeMaterialBindingAPI(child).ComputeBoundMaterial(), data, materials);
                VtIntArray faces;
                if (!subset.GetIndicesAttr().Get(&faces, UsdTimeCode::Default()))
                    continue;
                for (int face : faces)
                {
                    if (face < 0 || static_cast<size_t>(face) >= faceCounts.size())
                        throw std::runtime_error("USD material subset face is out of range: " + path);
                    if (assigned[static_cast<size_t>(face)])
                        throw std::runtime_error("USD material face subsets overlap: " + path);
                    assigned[static_cast<size_t>(face)] = 1u;
                    faceMaterials[static_cast<size_t>(face)] = subsetMaterial;
                }
            }

            TfToken orientation;
            mesh.GetOrientationAttr().Get(&orientation);
            const bool flipWinding = orientation == UsdGeomTokens->leftHanded;
            bool doubleSided = false;
            mesh.GetDoubleSidedAttr().Get(&doubleSided, UsdTimeCode::Default());
            std::unordered_map<uint32_t, MeshBuilder> builders;
            uint32_t faceCornerOffset = 0u;
            for (uint32_t face = 0; face < faceCounts.size(); ++face)
            {
                const uint32_t count = static_cast<uint32_t>(faceCounts[face]);
                if (!holes.contains(face))
                {
                    std::vector<std::array<uint32_t, 3>> triangles;
                    try
                    {
                        triangles = triangulate_polygon(
                            points, faceVertices, faceCornerOffset, count);
                    }
                    catch (const std::exception &error)
                    {
                        throw std::runtime_error(
                            "USD mesh " + path + " face " +
                            std::to_string(face) + ": " + error.what());
                    }
                    auto &builder = builders[faceMaterials[face]];
                    builder.mesh.material_id = faceMaterials[face];
                    builder.mesh.double_sided = doubleSided;
                    for (auto triangle : triangles)
                    {
                        if (flipWinding) std::swap(triangle[1], triangle[2]);
                        for (uint32_t corner : triangle)
                        {
                            const int point = faceVertices[corner];
                            if (point < 0 || static_cast<size_t>(point) >= points.size())
                                throw std::runtime_error("USD mesh point index is out of range: " + path);
                            const uint32_t pointIndex = static_cast<uint32_t>(point);
                            const uint32_t normalIndex = normals.empty() ? no_attribute :
                                attribute_index(normalInterpolation, face, pointIndex, corner);
                            const uint32_t uvIndex = uvs.empty() ? no_attribute :
                                attribute_index(st.GetInterpolation(), face, pointIndex, corner);
                            const uint32_t colorIndex = (!color3 && !color4) ? no_attribute :
                                attribute_index(displayColor.GetInterpolation(), face, pointIndex, corner);
                            if (normalIndex != no_attribute && normalIndex >= normals.size())
                                throw std::runtime_error("USD normal index is out of range: " + path);
                            if (uvIndex != no_attribute && uvIndex >= uvs.size())
                                throw std::runtime_error("USD st index is out of range: " + path);
                            const size_t colorCount = color3
                                ? colors.UncheckedGet<VtVec3fArray>().size()
                                : color4 ? colors.UncheckedGet<VtVec4fArray>().size() : 0u;
                            if (colorIndex != no_attribute && colorIndex >= colorCount)
                                throw std::runtime_error("USD displayColor index is out of range: " + path);
                            builder.mesh.indices.push_back(append_vertex(
                                builder,
                                {pointIndex, normalIndex, uvIndex, colorIndex},
                                points, normals, uvs, colors, color3, color4));
                        }
                    }
                }
                faceCornerOffset += count;
            }

            std::vector<uint32_t> meshIds;
            for (auto &[id, builder] : builders)
            {
                if (builder.mesh.indices.empty()) continue;
                builder.mesh.source_path = path;
                meshIds.push_back(static_cast<uint32_t>(data.meshes.size()));
                data.meshes.emplace_back(std::move(builder.mesh));
            }
            meshCache.emplace(path, meshIds);
            return meshIds;
        }

        static std::array<float, 12> to_nanite_transform(const GfMatrix4d &matrix)
        {
            std::array<float, 12> result{};
            for (size_t row = 0; row < 3u; ++row)
                for (size_t column = 0; column < 4u; ++column)
                    result[row * 4u + column] =
                        static_cast<float>(matrix[column][row]);
            return result;
        }

        static GfMatrix4d scene_conversion(const UsdStageRefPtr &stage)
        {
            const double meters = UsdGeomGetStageMetersPerUnit(stage);
            if (!std::isfinite(meters) || meters <= 0.0)
                throw std::runtime_error("USD stage has an invalid metersPerUnit value");
            GfMatrix4d unit(1.0);
            unit.SetScale(meters);
            GfMatrix4d basis(1.0);
            const TfToken up = UsdGeomGetStageUpAxis(stage);
            if (up == UsdGeomTokens->z)
                basis.SetRotate(GfRotation(GfVec3d(1.0, 0.0, 0.0), -90.0));
            else if (up == UsdGeomTokens->x)
                basis.SetRotate(GfRotation(GfVec3d(0.0, 0.0, 1.0), 90.0));
            else if (up != UsdGeomTokens->y)
                throw std::runtime_error("USD stage has an unsupported upAxis: " + up.GetString());
            return unit * basis;
        }

        static void add_instance(
            scene::Data &data, const std::vector<uint32_t> &meshIds,
            const GfMatrix4d &transform,
            const InstanceReceiver *receiver,
            uint64_t &emitted_instances)
        {
            const auto packed = to_nanite_transform(transform);
            for (uint32_t meshId : meshIds) {
                if (receiver) {
                    (*receiver)(meshId, packed);
                    ++emitted_instances;
                } else {
                    data.instances.push_back({meshId, packed});
                }
            }
        }

        static std::vector<uint32_t> import_mesh_and_deliver(
            const UsdGeomMesh &mesh, scene::Data &data,
            std::unordered_map<std::string, uint32_t> &materials,
            std::unordered_map<std::string, std::vector<uint32_t>> &mesh_cache,
            const MeshReceiver *receiver)
        {
            const size_t first_new_mesh = data.meshes.size();
            auto ids = import_mesh(mesh, data, materials, mesh_cache);
            if (receiver) {
                for (size_t i = first_new_mesh; i < data.meshes.size(); ++i) {
                    auto &source = data.meshes[i];
                    const uint32_t material_id = source.material_id;
                    const auto &material = material_id < data.materials.size()
                        ? data.materials[material_id] : data.materials.front();
                    (*receiver)(static_cast<uint32_t>(i),
                                std::move(source), material);
                    // A receiver taking Mesh&& may compile without moving it.
                    // Keep the sequential ID slot but release the raw mesh
                    // immediately rather than retaining a second entire model.
                    source = scene::Mesh{};
                }
            }
            return ids;
        }

        template<typename T>
        static VtArray<T> slice_array(
            const VtArray<T> &source, size_t first, size_t count)
        {
            if (source.empty()) return {};
            if (first > source.size() || count > source.size() - first)
                throw std::runtime_error("USD PointInstancer array range is invalid");
            VtArray<T> result(count);
            std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(first),
                        count, result.begin());
            return result;
        }

        // Use the untransformed prototype bounds with the exact placement
        // matrix. Unknown bounds are kept, never rejected by an origin test.
        static double range_origin_radius(const GfRange3d &range)
        {
            if (range.IsEmpty()) return std::numeric_limits<double>::infinity();
            const auto lo = range.GetMin(), hi = range.GetMax();
            double radius2 = 0.0;
            for (unsigned axis = 0u; axis < 3u; ++axis) {
                const double r = std::max(std::abs(lo[axis]), std::abs(hi[axis]));
                radius2 += r * r;
            }
            return std::sqrt(radius2);
        }

        static PlacementBounds placement_bounds(const GfRange3d &local,
                                                const GfMatrix4d &world)
        {
            if (local.IsEmpty()) return {};
            const auto lo = local.GetMin(), hi = local.GetMax();
            const auto center = world.Transform((lo + hi) * .5);
            const auto extent = (hi - lo) * .5;
            double ex = 0.0, ey = 0.0, ez = 0.0;
            for (unsigned i = 0u; i < 3u; ++i) {
                ex += std::abs(world[i][0]) * extent[i];
                ey += std::abs(world[i][1]) * extent[i];
                ez += std::abs(world[i][2]) * extent[i];
            }
            if (!std::isfinite(center[0]) || !std::isfinite(center[2]) ||
                !std::isfinite(center[1]) || !std::isfinite(ey) ||
                !std::isfinite(ex) || !std::isfinite(ez)) return {};
            // Round outward to cover floating-point cancellation at boundaries.
            const double pad = 1.e-7 * std::max({1.0, std::abs(center[0]),
                std::abs(center[2]), std::abs(center[1]), ex, ey, ez});
            return {center[0] - ex - pad, center[2] - ez - pad,
                    center[0] + ex + pad, center[2] + ez + pad, true,
                    center[1]-ey-pad, center[1]+ey+pad, true};
        }

        static bool selected(const Region *region, const Region *exclude,
                             const PlacementBounds &b)
        {
            return (!region || intersects(*region, b)) &&
                   (!exclude || !intersects(*exclude, b));
        }

        // Immutable stage metadata and compact instance-location index.
        // Build the point index on the first boundary/expansion request,
        // not during the initial one-cell startup.
        struct StageIndex {
            bool traversed{};
            std::vector<UsdPrim> meshes;
            // Immutable world bounds, filled lazily for regional queries.
            std::vector<std::optional<PlacementBounds>> mesh_bounds;
            std::vector<UsdGeomPointInstancer> instancers;
            std::unordered_set<std::string> validated;
            // Conservative static world bounds per point-instancer group.
            std::unordered_map<std::string, PlacementBounds> point_group_bounds;
            std::unordered_map<std::string, std::unique_ptr<world_chunks::PointIndex>> points;
            size_t indexed_points{};
            static constexpr size_t point_budget = 4u * 1024u * 1024u;
        };

        static scene::Data import_stage(
            const UsdStageRefPtr &stage,
            const MeshReceiver *mesh_receiver = nullptr,
            const InstanceReceiver *instance_receiver = nullptr,
            const AssemblyReceiver *assembly_receiver = nullptr,
            const AssemblyInstanceReceiver *assembly_instance_receiver = nullptr,
            const Region *region = nullptr,
            const BoundsReceiver *bounds_receiver = nullptr,
            const Region *exclude = nullptr,
            StageIndex *stage_index = nullptr,
            const std::function<void()> *checkpoint = nullptr,
            const ImportObserver *observer = nullptr)
        {
            auto check_cancel = [&] {
                if (checkpoint && *checkpoint) (*checkpoint)();
            };
            check_cancel();
            if ((mesh_receiver == nullptr) != (instance_receiver == nullptr))
                throw std::runtime_error("USD streaming requires both scene receivers");
            if ((assembly_receiver == nullptr) !=
                (assembly_instance_receiver == nullptr))
                throw std::runtime_error(
                    "USD assembly streaming requires both assembly receivers");
            if (assembly_receiver && !mesh_receiver)
                throw std::runtime_error(
                    "USD assembly streaming requires mesh receivers");
            const bool streaming = mesh_receiver != nullptr;
            // Radius zero is an unbounded world import, not a zero-sized
            // regional query. Retain the reader/index and cancellation path.
            const bool bounded_region = region && region->radius > 0.0;
            const bool needs_placement_bounds = bounded_region || exclude;
            scene::Data data;
            data.materials.emplace_back(); // Stable fallback material at index zero.
            std::unordered_map<std::string, uint32_t> materialCache;
            materialCache.emplace(std::string{}, 0u);
            std::unordered_map<std::string, std::vector<uint32_t>> meshCache;
            uint64_t emitted_instances = 0u;
            uint32_t next_assembly_id = 0u;
            const GfMatrix4d conversion = scene_conversion(stage);
            UsdGeomXformCache xforms(UsdTimeCode::Default());
            UsdGeomBBoxCache bounds(UsdTimeCode::Default(),
                {UsdGeomTokens->default_, UsdGeomTokens->render,
                 UsdGeomTokens->proxy, UsdGeomTokens->guide}, true, true);

            uint64_t groups_done = 0u, groups_total = 0u;
            auto report = [&](const char *phase, uint64_t done = 0u, uint64_t total = 0u) {
                if (observer && observer->progress) observer->progress(phase, groups_done, groups_total, done, total);
            };
            auto observe = [&](const GfMatrix4d &world, unsigned phase) {
                if (observer && observer->placement) observer->placement(world[3][0], world[3][2], phase);
            };
            report("Indexing USD stage");
            StageIndex local_index;
            auto &index = stage_index ? *stage_index : local_index;
            if (!index.traversed) {
                std::unordered_set<std::string> pointPrototypeRoots;
                std::vector<UsdPrim> meshes;
                std::vector<UsdGeomPointInstancer> instancers;
                size_t visited = 0u;
                // One stage traversal, not two. Keep partial discovery local
                // until it completes so cancellation never poisons the index.
                for (const UsdPrim &prim : UsdPrimRange(
                         stage->GetPseudoRoot(), UsdTraverseInstanceProxies())) {
                    if ((++visited & 1023u) == 0u) check_cancel();
                    if (UsdGeomPointInstancer instancer{prim}; instancer) {
                        instancers.emplace_back(instancer);
                        SdfPathVector prototypes;
                        instancer.GetPrototypesRel().GetTargets(&prototypes);
                        for (const auto &path : prototypes)
                            pointPrototypeRoots.insert(path.GetString());
                    }
                    if (UsdGeomMesh(prim)) meshes.push_back(prim);
                }
                if (!pointPrototypeRoots.empty()) {
                    meshes.erase(std::remove_if(meshes.begin(), meshes.end(),
                        [&](const UsdPrim &prim) {
                            if ((++visited & 1023u) == 0u) check_cancel();
                            // A mesh is a point prototype iff its path or one
                            // of its ancestors is a prototype root.
                            for (auto path = prim.GetPath(); !path.IsEmpty();
                                 path = path.GetParentPath()) {
                                if (pointPrototypeRoots.count(path.GetString())) return true;
                                if (path == SdfPath::AbsoluteRootPath()) break;
                            }
                            return false;
                        }), meshes.end());
                }
                check_cancel();
                index.mesh_bounds.resize(meshes.size());
                index.meshes = std::move(meshes);
                index.instancers = std::move(instancers);
                index.traversed = true;
            }

            groups_total = index.meshes.size() + index.instancers.size();
            // The whole-world view gets an inexpensive map before any mesh
            // compilation. Mesh origins are exact; point locations are
            // estimates until prototype transforms are evaluated. Never use
            // this visualization-only prepass to reject geometry.
            if (observer && observer->placement && !bounded_region) {
                uint64_t mapped = 0u;
                auto report_mapping = [&] {
                    if (observer->progress) observer->progress("Mapping source placement origins", mapped, groups_total, 0u, 0u);
                };
                report_mapping();
                for (const auto &prim : index.meshes) {
                    check_cancel();
                    const auto world = xforms.GetLocalToWorldTransform(prim) * conversion;
                    observe(world, 3u);
                    if ((++mapped & 63u) == 0u) report_mapping();
                }
                for (const auto &instancer : index.instancers) {
                    check_cancel();
                    VtVec3fArray point_positions;
                    if (instancer.GetPositionsAttr().Get(&point_positions, UsdTimeCode::Default())) {
                        const auto mask = instancer.ComputeMaskAtTime(UsdTimeCode::Default());
                        const auto world = xforms.GetLocalToWorldTransform(instancer.GetPrim()) * conversion;
                        const auto &points = std::as_const(point_positions);
                        for (size_t i = 0; i < points.size(); ++i) {
                            if ((i & 4095u) == 0u) check_cancel();
                            if (mask.size() == points.size() && !mask[i]) continue;
                            const auto p = world.Transform(GfVec3d(points[i]));
                            observer->placement(p[0], p[2], 3u);
                        }
                    }
                    ++mapped;
                    report_mapping();
                }
            }
            report("Importing meshes");
            for (size_t mesh_index = 0; mesh_index < index.meshes.size(); ++mesh_index) {
                check_cancel();
                if ((groups_done & 31u) == 0u) report("Importing meshes");
                const auto &prim = index.meshes[mesh_index];
                PlacementBounds placement{};
                if (needs_placement_bounds) {
                    auto &cached = index.mesh_bounds[mesh_index];
                    if (!cached) {
                        const auto world = xforms.GetLocalToWorldTransform(prim) * conversion;
                        cached = placement_bounds(
                            bounds.ComputeUntransformedBound(prim).ComputeAlignedRange(), world);
                    }
                    placement = *cached;
                    if (!selected(region, exclude, placement)) { ++groups_done; continue; }
                }
                UsdPrim sourcePrim = prim.IsInstanceProxy() ? prim.GetPrimInPrototype() : prim;
                UsdGeomMesh sourceMesh(sourcePrim);
                if (!sourceMesh)
                    throw std::runtime_error("USD instance proxy has no source mesh: " +
                                             prim.GetPath().GetString());
                const auto world = xforms.GetLocalToWorldTransform(prim) * conversion;
                observe(world, 0u);
                const auto before = emitted_instances;
                auto meshIds = import_mesh_and_deliver(
                    sourceMesh, data, materialCache, meshCache, mesh_receiver);
                if (bounds_receiver && *bounds_receiver) (*bounds_receiver)(placement);
                add_instance(data, meshIds, world,
                    instance_receiver, emitted_instances);
                observe(world, emitted_instances != before ? 1u : 2u);
                ++groups_done;
            }

            for (const auto &instancer : index.instancers)
            {
                check_cancel();
                const auto instancer_key = instancer.GetPath().GetString();
                if (bounded_region && !std::getenv("NANITE_REGION_EXACT_SCAN")) {
                    const auto cached = index.point_group_bounds.find(instancer_key);
                    if (cached != index.point_group_bounds.end() &&
                        !intersects(*region, cached->second)) { ++groups_done; continue; }
                    // USD's authored extent is the local bound of the
                    // instancer. Reject remote groups before reading their
                    // potentially enormous point/prototype arrays. Missing
                    // or invalid extents fall through to the exact path.
                    const auto extent_attr = instancer.GetExtentAttr();
                    VtVec3fArray extent;
                    if (extent_attr.HasAuthoredValueOpinion() &&
                        extent_attr.Get(&extent, UsdTimeCode::Default()) &&
                        extent.size() == 2u) {
                        const auto &lo = std::as_const(extent)[0];
                        const auto &hi = std::as_const(extent)[1];
                        bool valid = true;
                        for (unsigned axis = 0; axis < 3u; ++axis)
                            valid = valid && std::isfinite(lo[axis]) &&
                                std::isfinite(hi[axis]) && lo[axis] <= hi[axis];
                        if (valid) {
                            const auto world = xforms.GetLocalToWorldTransform(instancer.GetPrim()) * conversion;
                            const auto box = placement_bounds(GfRange3d(GfVec3d(lo), GfVec3d(hi)), world);
                            if (box.valid && !intersects(*region, box)) {
                                ++groups_done;
                                continue;
                            }
                        }
                    }
                }
                report("Reading point instancer");
                VtIntArray protoIndices;
                if (!instancer.GetProtoIndicesAttr().Get(
                        &protoIndices, UsdTimeCode::Default()))
                    throw std::runtime_error("USD PointInstancer is missing protoIndices: " +
                                             instancer.GetPath().GetString());
                const auto mask = instancer.ComputeMaskAtTime(UsdTimeCode::Default());
                if (!mask.empty() && mask.size() != protoIndices.size())
                    throw std::runtime_error("USD PointInstancer mask count mismatch: " +
                                             instancer.GetPath().GetString());
                SdfPathVector prototypePaths;
                instancer.GetPrototypesRel().GetTargets(&prototypePaths);
                if (!index.validated.count(instancer_key)) {
                    for (int prototypeIndex : protoIndices) {
                        if (prototypeIndex < 0 ||
                            static_cast<size_t>(prototypeIndex) >= prototypePaths.size())
                            throw std::runtime_error(
                                "USD PointInstancer protoIndex is out of range: " + instancer_key);
                    }
                    index.validated.insert(instancer_key);
                }
                std::vector<std::vector<std::pair<std::vector<uint32_t>, GfMatrix4d>>> prototypes(prototypePaths.size());
                std::vector<uint8_t> prototypeReady(prototypePaths.size(), 0u);
                std::vector<GfRange3d> prototypeBounds(prototypePaths.size());
                std::vector<double> prototypeRadii(prototypePaths.size(),
                    std::numeric_limits<double>::infinity());
                std::vector<UsdPrim> roots;
                roots.reserve(prototypePaths.size());
                std::vector<uint32_t> assemblyIds(prototypePaths.size(),
                                                   std::numeric_limits<uint32_t>::max());
                for (const auto &path : prototypePaths) {
                    UsdPrim root = stage->GetPrimAtPath(path);
                    if (!root)
                        throw std::runtime_error("USD PointInstancer prototype is missing: " + path.GetString());
                    if (needs_placement_bounds) {
                        prototypeBounds[roots.size()] =
                            bounds.ComputeUntransformedBound(root).ComputeAlignedRange();
                        // Local bound includes the prototype root transform;
                        // rotation about the instance origin cannot enlarge
                        // this sphere, and scale is accounted for below.
                        prototypeRadii[roots.size()] = range_origin_radius(
                            bounds.ComputeLocalBound(root).ComputeAlignedRange());
                    }
                    roots.push_back(root);
                }
                auto ensure_prototype = [&](size_t prototypeIndex) {
                    if (prototypeReady[prototypeIndex]) return;
                    check_cancel();
                    const UsdPrim &root = roots[prototypeIndex];
                    auto &prototype = prototypes[prototypeIndex];
                    for (const UsdPrim &prim : UsdPrimRange(root, UsdTraverseInstanceProxies())) {
                        check_cancel();
                        UsdGeomMesh mesh(prim);
                        if (!mesh) continue;
                        UsdPrim sourcePrim = prim.IsInstanceProxy() ? prim.GetPrimInPrototype() : prim;
                        auto meshIds = import_mesh_and_deliver(UsdGeomMesh(sourcePrim),
                            data, materialCache, meshCache, mesh_receiver);
                        bool resets = false;
                        auto relative = xforms.ComputeRelativeTransform(prim, root, &resets);
                        prototype.emplace_back(std::move(meshIds), relative);
                    }
                    if (assembly_receiver) {
                        std::vector<AssemblyPart> parts;
                        for (const auto &[meshIds, relative] : prototype) {
                            const auto localTransform = to_nanite_transform(relative);
                            for (uint32_t meshId : meshIds)
                                parts.push_back({meshId, localTransform});
                        }
                        if (!parts.empty()) {
                            if (next_assembly_id == std::numeric_limits<uint32_t>::max())
                                throw std::runtime_error("USD scene contains too many point-instancer prototypes");
                            const uint32_t id = next_assembly_id++;
                            assemblyIds[prototypeIndex] = id;
                            (*assembly_receiver)(id, std::move(parts));
                        }
                    }
                    prototypeReady[prototypeIndex] = 1u;
                };
                if (!region)
                    for (size_t i = 0; i < prototypes.size(); ++i)
                        ensure_prototype(i);
                std::vector<uint64_t> points_per_prototype(prototypes.size(), 0u);

                const GfMatrix4d instancerWorld =
                    xforms.GetLocalToWorldTransform(instancer.GetPrim());
                VtVec3fArray positions, velocities, accelerations, scales;
                UsdTimeCode velocitiesSampleTime, angularVelocitiesSampleTime;
                if (!UsdGeom_GetPositionsVelocitiesAndAccelerations(
                        instancer.GetPositionsAttr(), instancer.GetVelocitiesAttr(),
                        instancer.GetAccelerationsAttr(), UsdTimeCode::Default(),
                        protoIndices.size(), &positions, &velocities,
                        &velocitiesSampleTime, &accelerations,
                        instancer.GetPrim()))
                    throw std::runtime_error("Could not read USD PointInstancer positions: " +
                                             instancer.GetPath().GetString());
                (void)UsdGeom_GetScales(
                    instancer.GetScalesAttr(), UsdTimeCode::Default(),
                    protoIndices.size(), &scales, instancer.GetPrim());

                VtVec3fArray angularVelocities;
                UsdAttribute orientationsAttr;
                const bool orientationsAreFloat =
                    instancer.UsesOrientationsf(&orientationsAttr);
                VtQuatfArray orientationsFloat;
                VtQuathArray orientationsHalf;
                if (orientationsAreFloat) {
                    (void)UsdGeom_GetOrientationsAndAngularVelocities(
                        orientationsAttr, instancer.GetAngularVelocitiesAttr(),
                        UsdTimeCode::Default(), protoIndices.size(),
                        &orientationsFloat, &angularVelocities,
                        &angularVelocitiesSampleTime, instancer.GetPrim());
                } else {
                    (void)UsdGeom_GetOrientationsAndAngularVelocities(
                        orientationsAttr, instancer.GetAngularVelocitiesAttr(),
                        UsdTimeCode::Default(), protoIndices.size(),
                        &orientationsHalf, &angularVelocities,
                        &angularVelocitiesSampleTime, instancer.GetPrim());
                }

                UsdStageWeakPtr weakStage = instancer.GetPrim().GetStage();
                std::vector<bool> noMask;
                const auto instancerToWorld = instancerWorld * conversion;
                double worldNorm2 = 0.0;
                for (unsigned i = 0u; i < 3u; ++i)
                    for (unsigned j = 0u; j < 3u; ++j)
                        worldNorm2 += instancerToWorld[i][j] * instancerToWorld[i][j];
                const double worldNorm = std::sqrt(worldNorm2);
                // Only use the static-position bound when time-sampled motion
                // cannot displace the point away from its sampled position.
                const bool broadPhase = needs_placement_bounds && velocities.empty() &&
                    accelerations.empty() && positions.size() == protoIndices.size() &&
                    (scales.empty() || scales.size() == positions.size()) &&
                    !std::getenv("NANITE_REGION_EXACT_SCAN");
                auto point_bound_3d = [&](size_t i) {
                    const auto center = instancerToWorld.Transform(GfVec3d(std::as_const(positions)[i]));
                    double scale = 1.0;
                    if (!scales.empty())
                        scale = std::max({std::abs(double(std::as_const(scales)[i][0])),
                            std::abs(double(std::as_const(scales)[i][1])), std::abs(double(std::as_const(scales)[i][2]))});
                    const double reach = prototypeRadii[std::as_const(protoIndices)[i]] * scale * worldNorm;
                    return std::array<double,4>{center[0],center[1],center[2],reach*1.001+1.e-4};
                };
                auto point_bound = [&](size_t i) {
                    const auto p=point_bound_3d(i);
                    return world_chunks::PointBound{p[0],p[2],p[3]};
                };
                const bool capture_group_bounds = bounded_region && broadPhase && stage_index &&
                    !index.point_group_bounds.count(instancer_key);
                bool group_bounds_known = true;
                PlacementBounds group_bounds{};
                auto record_group_bound = [&](const world_chunks::PointBound &p) {
                    if (!capture_group_bounds) return;
                    if (!std::isfinite(p.x) || !std::isfinite(p.z) || !std::isfinite(p.reach) || p.reach < 0.) {
                        group_bounds_known = false; return;
                    }
                    if (!group_bounds.valid) group_bounds = {p.x-p.reach,p.z-p.reach,p.x+p.reach,p.z+p.reach,true};
                    else {
                        group_bounds.min_x = std::min(group_bounds.min_x,p.x-p.reach);
                        group_bounds.min_z = std::min(group_bounds.min_z,p.z-p.reach);
                        group_bounds.max_x = std::max(group_bounds.max_x,p.x+p.reach);
                        group_bounds.max_z = std::max(group_bounds.max_z,p.z+p.reach);
                    }
                };
                auto may_intersect = [&](size_t i) {
                    if (!broadPhase) return true;
                    const auto xyzr=point_bound_3d(i);
                    const world_chunks::PointBound p{xyzr[0],xyzr[2],xyzr[3]};
                    record_group_bound(p);
                    if (!std::isfinite(p.reach) || !std::isfinite(p.x) || !std::isfinite(p.z))
                        return true;
                    if (bounded_region) {
                        const double dx = std::abs(p.x - region->center[0]);
                        const double dz = std::abs(p.z - region->center[2]);
                        const double dy = region->vertical ? std::abs(xyzr[1]-region->center[1]) : 0.;
                        const double limit = region->radius + p.reach;
                        if (region->square ? (dx > limit || dy > limit || dz > limit)
                            : (dx * dx + dy * dy + dz * dz > limit * limit)) return false;
                        // Reject a point before transform/mesh expansion when
                        // its conservative prototype sphere cannot touch
                        // any of the actual missing cells (not their AABB).
                        if(region->cell_filter&&std::isfinite(xyzr[1])) {
                            const PlacementBounds box{p.x-p.reach,p.z-p.reach,
                                p.x+p.reach,p.z+p.reach,true,
                                xyzr[1]-p.reach,xyzr[1]+p.reach,true};
                            if(!region->cell_filter(box))return false;
                        }
                    }
                    // If the entire conservative sphere lies in the old
                    // square, this placement is already in the retained set.
                    if (exclude && exclude->square &&
                        std::abs(p.x - exclude->center[0]) + p.reach <= exclude->radius &&
                        std::abs(p.z - exclude->center[2]) + p.reach <= exclude->radius)
                        return false;
                    return true;
                };
                const world_chunks::PointIndex *point_index = nullptr;
                if (bounded_region && broadPhase && stage_index && exclude && !capture_group_bounds) {
                    auto found = index.points.find(instancer_key);
                    if (found != index.points.end()) point_index = found->second.get();
                    else if (protoIndices.size() <= StageIndex::point_budget - index.indexed_points) {
                        auto created = std::make_unique<world_chunks::PointIndex>(
                            uint32_t(protoIndices.size()), point_bound);
                        point_index = created.get();
                        index.points.emplace(instancer_key, std::move(created));
                        index.indexed_points += protoIndices.size();
                    }
                }
                auto gather = [&](const auto &source, const std::vector<size_t> &indices) {
                    using Array = std::decay_t<decltype(source)>;
                    if (source.empty()) return Array{};
                    if (source.size() != protoIndices.size())
                        throw std::runtime_error("USD PointInstancer array count mismatch");
                    Array result(indices.size());
                    for (size_t j = 0; j < indices.size(); ++j)
                        result[j] = source[indices[j]];
                    return result;
                };
                const size_t transformBatchSize = bounded_region ? 16384u : 131072u;
                auto compute_transform_batch = [&](const std::vector<size_t> &indices,
                                                    const auto &sourceOrientations) {
                    VtIntArray batchIndices = gather(protoIndices, indices);
                    VtVec3fArray batchPositions = gather(positions, indices);
                    VtVec3fArray batchVelocities = gather(velocities, indices);
                    VtVec3fArray batchAccelerations = gather(accelerations, indices);
                    VtVec3fArray batchScales = gather(scales, indices);
                    VtVec3fArray batchAngularVelocities = gather(angularVelocities, indices);
                    auto batchOrientations = gather(sourceOrientations, indices);
                    VtArray<GfMatrix4d> result;
                    if (!UsdGeomPointInstancer::ComputeInstanceTransformsAtTime(
                            &result, weakStage, UsdTimeCode::Default(),
                            batchIndices, batchPositions, batchVelocities,
                            velocitiesSampleTime, batchAccelerations, batchScales,
                            batchOrientations, batchAngularVelocities,
                            angularVelocitiesSampleTime, prototypePaths, noMask))
                        throw std::runtime_error(
                            "Could not evaluate USD PointInstancer transforms: " +
                            instancer.GetPath().GetString());
                    if (result.size() != indices.size())
                        throw std::runtime_error(
                            "USD PointInstancer transform count mismatch: " +
                            instancer.GetPath().GetString());
                    return result;
                };

                uint64_t processed_points = 0u;
                report("Importing point instances", 0u, protoIndices.size());
                std::vector<size_t> candidates;
                candidates.reserve(std::min(transformBatchSize, protoIndices.size()));
                auto process_candidates = [&] {
                    check_cancel();
                    if (candidates.empty()) return;
                    VtArray<GfMatrix4d> instanceTransforms = orientationsAreFloat
                        ? compute_transform_batch(candidates, orientationsFloat)
                        : compute_transform_batch(candidates, orientationsHalf);
                    for (size_t local = 0; local < candidates.size(); ++local)
                    {
                        const size_t i = candidates[local];
                        const int prototypeIndex = protoIndices[i];
                        if (prototypeIndex < 0 ||
                            static_cast<size_t>(prototypeIndex) >= prototypes.size())
                            throw std::runtime_error(
                                "USD PointInstancer protoIndex is out of range: " +
                                instancer.GetPath().GetString());
                        const GfMatrix4d world =
                            instanceTransforms[local] * instancerWorld * conversion;
                        PlacementBounds placement{};
                        if (needs_placement_bounds) {
                            placement = placement_bounds(prototypeBounds[prototypeIndex], world);
                            if (!selected(region, exclude, placement)) continue;
                        }
                        observe(world, 0u);
                        const auto before = emitted_instances;
                        ensure_prototype(static_cast<size_t>(prototypeIndex));
                        ++points_per_prototype[prototypeIndex];
                        if (assembly_instance_receiver) {
                            if (assemblyIds[prototypeIndex] ==
                                std::numeric_limits<uint32_t>::max()) {
                                observe(world, 2u);
                                continue;
                            }
                            if (bounds_receiver && *bounds_receiver)
                                (*bounds_receiver)(placement);
                            (*assembly_instance_receiver)(
                                assemblyIds[prototypeIndex],
                                to_nanite_transform(world));
                            for (const auto &[meshIds, relative] :
                                 prototypes[prototypeIndex]) {
                                (void)relative;
                                emitted_instances += meshIds.size();
                            }
                        } else {
                            for (const auto &[meshIds, relative] :
                                 prototypes[prototypeIndex])
                                add_instance(data, meshIds,
                                    relative * instanceTransforms[local] *
                                    instancerWorld * conversion,
                                    instance_receiver, emitted_instances);
                        }
                        observe(world, emitted_instances != before ? 1u : 2u);
                        if ((local & 1023u) == 0u) report("Importing point instances", processed_points + local + 1u, protoIndices.size());
                    }
                    processed_points += candidates.size();
                    candidates.clear();
                    report("Importing point instances", processed_points, protoIndices.size());
                };
                size_t tested = 0u;
                auto feed = [&](size_t i) {
                    if ((++tested & 1023u) == 0u) check_cancel();
                    if ((!mask.empty() && !mask[i]) || !may_intersect(i)) return;
                    candidates.push_back(i);
                    if (candidates.size() == transformBatchSize) process_candidates();
                };
                if (point_index)
                    point_index->query(region->center[0], region->center[2], region->radius, feed);
                else
                    for (size_t i = 0; i < protoIndices.size(); ++i) feed(i);
                process_candidates();
                if (capture_group_bounds && group_bounds_known && group_bounds.valid && !point_index)
                    index.point_group_bounds.emplace(instancer_key, group_bounds);
                ++groups_done;
                report("Importing source groups");
                if (FILE *stats = debug_usd_stats_file()) {
                    for (size_t i = 0; i < prototypes.size(); ++i) {
                        size_t assets = 0;
                        for (const auto &[meshIds, relative] : prototypes[i]) {
                            (void)relative;
                            assets += meshIds.size();
                        }
                        std::fprintf(stats, "%s,%zu,%s,%llu,%zu,%zu,%llu\n",
                            instancer.GetPath().GetString().c_str(), i,
                            prototypePaths[i].GetString().c_str(),
                            static_cast<unsigned long long>(points_per_prototype[i]),
                            prototypes[i].size(), assets,
                            static_cast<unsigned long long>(points_per_prototype[i] * assets));
                    }
                    std::fflush(stats);
                }
            }

            check_cancel();
            report("Source import complete");
            const bool has_meshes = streaming
                ? !meshCache.empty() : !data.meshes.empty();
            const bool has_instances = streaming
                ? emitted_instances != 0u : !data.instances.empty();
            // An empty chunk or a delta containing no new objects is valid.
            if (!region && (!has_meshes || !has_instances))
                throw std::runtime_error("USD stage contains no supported UsdGeomMesh instances");
            return data;
        }
    }

    void register_plugins(const char *executable)
    {
        namespace fs = std::filesystem;
        if (!executable || !*executable)
            throw std::runtime_error("Cannot locate the USD runtime plugin directory");
        const fs::path directory = fs::absolute(executable).parent_path() / "usd";
        if (!fs::is_directory(directory))
            throw std::runtime_error("USD plugin directory is missing: " + directory.string());

        auto &registry = PlugRegistry::GetInstance();
        for (const auto &entry : fs::recursive_directory_iterator(directory))
        {
            if (entry.is_regular_file() && entry.path().filename() == "plugInfo.json")
                registry.RegisterPlugins(entry.path().string());
        }
    }

    static UsdStageRefPtr open_scene_stage(const char *path, bool complete = true)
    {
        if (!path || !*path) throw std::runtime_error("A USD scene path is required");
        const std::filesystem::path file(path);
        std::string extension = file.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (extension == ".glb" || extension == ".gltf")
            throw std::runtime_error(
                "GLB is an interchange format. Convert the scene to USD before runtime loading.");

        UsdStageRefPtr stage = UsdStage::Open(
            std::filesystem::absolute(file).string(), UsdStage::LoadNone);
        if (!stage)
            throw std::runtime_error("OpenUSD could not open scene: " + file.string());
        if (complete) stage->Load(); // explicit offline/full-scene import only
        return stage;
    }

    struct RegionalReader::Impl {
        std::string path;
        UsdStageRefPtr stage;
        detail::StageIndex index;
        uint64_t revision = 1u;
        explicit Impl(const char *p) : path(p), stage(open_scene_stage(p, false)) {}
        void ensure_stage() {
            if (!stage) {
                stage = open_scene_stage(path.c_str(), false);
                ++revision;
            }
        }
    };
    RegionalReader::RegionalReader(const char *path)
        : _impl(std::make_shared<Impl>(path)) {}
    void RegionalReader::release_stage()
    {
        _impl->index = detail::StageIndex{};
        _impl->stage = UsdStageRefPtr{};
        ++_impl->revision;
    }

    uint64_t RegionalReader::prepare_region(const Region &region,
                                           const std::function<void()> &checkpoint)
    {
        _impl->ensure_stage();
        auto &stage = _impl->stage;
        auto cancel = [&] { if (checkpoint) checkpoint(); };
        auto invalidate = [&] {
            _impl->index = detail::StageIndex{};
            ++_impl->revision;
        };
        // Opening with LoadNone avoids composing every payload upfront.
        // Payloads with no trustworthy authored model extents must be loaded
        // conservatively; references are composed by USD independently.
        for (;;) {
            cancel();
            const auto paths = stage->FindLoadable();
            SdfPathSet unloaded;
            for (const auto &path : paths) {
                auto prim = stage->GetPrimAtPath(path);
                if (prim && !prim.IsLoaded()) unloaded.insert(path);
            }
            if (unloaded.empty()) break;
            SdfPathSet dependencies;
            if (region.radius > 0.) {
                // A prototype can reside far from its instancer. Do not
                // spatially reject a payload required by a composed instancer.
                for (const auto &prim : UsdPrimRange(
                         stage->GetPseudoRoot(), UsdTraverseInstanceProxies())) {
                    if (UsdGeomPointInstancer instancer{prim}; instancer) {
                        SdfPathVector targets;
                        instancer.GetPrototypesRel().GetTargets(&targets);
                        dependencies.insert(targets.begin(), targets.end());
                    }
                }
            }
            UsdGeomXformCache xforms(UsdTimeCode::Default());
            const auto conversion = detail::scene_conversion(stage);
            SdfPathSet entering;
            for (const auto &path : unloaded) {
                cancel();
                bool needed = !(region.radius > 0.);
                for (const auto &target : dependencies)
                    if (target.HasPrefix(path) || path.HasPrefix(target)) {
                        needed = true;
                        break;
                    }
                if (!needed) {
                    const auto prim = stage->GetPrimAtPath(path);
                    const auto attr = prim.GetAttribute(TfToken("extentsHint"));
                    VtVec3fArray extents;
                    bool known = attr && attr.HasAuthoredValueOpinion() &&
                        attr.Get(&extents, UsdTimeCode::Default()) &&
                        extents.size() >= 2u && extents.size() % 2u == 0u;
                    GfRange3d range;
                    if (known) {
                        const auto &values = std::as_const(extents);
                        for (size_t i = 0; i < values.size(); i += 2u) {
                            const auto &lo = values[i], &hi = values[i+1u];
                            for (unsigned axis = 0; axis < 3u; ++axis)
                                known = known && std::isfinite(lo[axis]) &&
                                    std::isfinite(hi[axis]) && lo[axis] <= hi[axis];
                            if (!known) break;
                            range.UnionWith(GfRange3d(GfVec3d(lo), GfVec3d(hi)));
                        }
                    }
                    const auto box = known ? detail::placement_bounds(range,
                        xforms.GetLocalToWorldTransform(prim) * conversion) : PlacementBounds{};
                    needed = !box.valid || intersects(region, box);
                }
                if (needed) entering.insert(path);
            }
            if (entering.empty()) break;
            // Do not load descendants blindly: newly revealed nested payloads
            // are tested on the next iteration. Reset cached prim handles
            // before composition changes, including cancellation/error paths.
            invalidate();
            stage->LoadAndUnload(entering, SdfPathSet{}, UsdLoadWithoutDescendants);
            for (const auto &path : entering) {
                const auto prim = stage->GetPrimAtPath(path);
                if (prim && !prim.IsLoaded())
                    throw std::runtime_error("Could not load USD payload: " + path.GetString());
            }
            std::fprintf(stderr, "[usd] composed %zu entering/dependency payloads\n", entering.size());
        }
        return _impl->revision;
    }

    std::array<float, 3> RegionalReader::suggest_start() const
    {
        _impl->ensure_stage();
        // Only used when an unspecified origin contains no supported mesh.
        // Authored extents hints can avoid evaluating the full world bound.
        UsdGeomBBoxCache cache(UsdTimeCode::Default(),
            {UsdGeomTokens->default_, UsdGeomTokens->render,
             UsdGeomTokens->proxy, UsdGeomTokens->guide}, true, true);
        auto box = cache.ComputeWorldBound(_impl->stage->GetPseudoRoot());
        const auto range = box.ComputeAlignedRange();
        if (range.IsEmpty())
            throw std::runtime_error("Cannot infer a USD start position; set NANITE_START_POSITION=x,y,z");
        const auto center = detail::scene_conversion(_impl->stage).Transform(
            (range.GetMin() + range.GetMax()) * .5);
        std::array<float, 3> result{float(center[0]), float(center[1]), float(center[2])};
        for (float v : result)
            if (!std::isfinite(v)) throw std::runtime_error("USD bounds are not finite");
        return result;
    }

    PlacementBounds RegionalReader::world_bounds() const
    {
        _impl->ensure_stage();
        UsdGeomBBoxCache cache(UsdTimeCode::Default(),
            {UsdGeomTokens->default_, UsdGeomTokens->render,
             UsdGeomTokens->proxy, UsdGeomTokens->guide}, true, true);
        const auto range = cache.ComputeWorldBound(_impl->stage->GetPseudoRoot()).ComputeAlignedRange();
        return detail::placement_bounds(range, detail::scene_conversion(_impl->stage));
    }

    void RegionalReader::stream(const Region &region,
                                const MeshReceiver &mesh_receiver,
                                const InstanceReceiver &instance_receiver,
                                const AssemblyReceiver &assembly_receiver,
                                const AssemblyInstanceReceiver &assembly_instance_receiver,
                                const BoundsReceiver &bounds_receiver,
                                const Region *exclude,
                                const std::function<void()> &checkpoint,
                                const ImportObserver *observer)
    {
        if (!mesh_receiver || !instance_receiver || !assembly_receiver ||
            !assembly_instance_receiver)
            throw std::runtime_error("USD regional receivers must all be provided");
        _impl->ensure_stage();
        (void)detail::import_stage(_impl->stage, &mesh_receiver, &instance_receiver,
            &assembly_receiver, &assembly_instance_receiver, &region,
            &bounds_receiver, exclude, &_impl->index, &checkpoint, observer);
    }

    scene::Data load_scene(const char *path)
    {
        return detail::import_stage(open_scene_stage(path));
    }

    void stream_scene(
        const char *path, const MeshReceiver &mesh_receiver,
        const InstanceReceiver &instance_receiver)
    {
        if (!mesh_receiver || !instance_receiver)
            throw std::runtime_error("USD scene receivers must both be provided");
        (void)detail::import_stage(
            open_scene_stage(path), &mesh_receiver, &instance_receiver);
    }

    void stream_scene_hierarchical(
        const char *path, const MeshReceiver &mesh_receiver,
        const InstanceReceiver &instance_receiver,
        const AssemblyReceiver &assembly_receiver,
        const AssemblyInstanceReceiver &assembly_instance_receiver)
    {
        if (!mesh_receiver || !instance_receiver || !assembly_receiver ||
            !assembly_instance_receiver)
            throw std::runtime_error(
                "USD hierarchical scene receivers must all be provided");
        (void)detail::import_stage(open_scene_stage(path), &mesh_receiver,
            &instance_receiver, &assembly_receiver,
            &assembly_instance_receiver);
    }
}
#endif
