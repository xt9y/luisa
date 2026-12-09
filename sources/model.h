#pragma once

#include "sources/scene.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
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
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define NANITE_IMPLEMENTATION
#include <nanite.h>
#undef NANITE_IMPLEMENTATION

PXR_NAMESPACE_USING_DIRECTIVE

namespace model
{
    using NaniteScene = std::unique_ptr<nanite_scene, decltype(&nanite_scene_destroy)>;

    static void check(int ok)
    {
        if (!ok) throw std::runtime_error(nanite_error());
    }

    class Scene
    {
    private:
        scene::Data _source;
        NaniteScene _nanite{nullptr, nanite_scene_destroy};

        void _build_nanite()
        {
            if (_nanite) return;
            if (_source.meshes.empty() || _source.instances.empty())
                throw std::runtime_error("USD scene contains no supported mesh instances");

            NaniteScene built(nanite_scene_create(), nanite_scene_destroy);
            check(bool(built));

            std::vector<uint32_t> meshIds;
            meshIds.reserve(_source.meshes.size());
            for (const auto &source : _source.meshes)
            {
                nanite_mesh mesh{};
                mesh.vertex_count = source.positions.size() / 3u;
                mesh.positions = source.positions.data();
                mesh.normals = source.normals.empty() ? nullptr : source.normals.data();
                mesh.uvs = source.uvs.empty() ? nullptr : source.uvs.data();
                mesh.index_count = source.indices.size();
                mesh.indices = source.indices.empty() ? nullptr : source.indices.data();
                mesh.material_id = source.material_id;

                const scene::Material *material = source.material_id < _source.materials.size()
                    ? &_source.materials[source.material_id]
                    : nullptr;
                if (material)
                    std::copy(material->base_color.begin(), material->base_color.end(),
                              mesh.base_color);
                else {
                    mesh.base_color[0] = mesh.base_color[1] = mesh.base_color[2] = 0.7f;
                    mesh.base_color[3] = 1.0f;
                }

                uint32_t id = nanite_add_mesh(built.get(), &mesh);
                check(id != NANITE_INVALID_ID);
                meshIds.push_back(id);
            }

            for (const auto &instance : _source.instances)
            {
                if (instance.mesh_id >= meshIds.size())
                    throw std::runtime_error("USD importer produced an invalid mesh reference");
                check(nanite_add_spatial_instance(
                    built.get(), meshIds[instance.mesh_id], instance.transform.data(),
                    instance.chunk_size));
            }
            _nanite = std::move(built);
        }

    public:
        explicit Scene(scene::Data source) : _source(std::move(source)) {}
        Scene(Scene &&) noexcept = default;
        Scene &operator=(Scene &&) noexcept = default;
        Scene(const Scene &) = delete;
        Scene &operator=(const Scene &) = delete;

        nanite_scene *get()
        {
            _build_nanite();
            return _nanite.get();
        }

        void reset()
        {
            _nanite.reset();
            _source = {};
        }
    };

    namespace usd_detail
    {
        constexpr uint32_t no_attribute = std::numeric_limits<uint32_t>::max();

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
            std::vector<std::array<uint32_t, 3>> result;
            result.reserve(count - 2u);
            if (count == 3u)
            {
                result.push_back({begin, begin + 1u, begin + 2u});
                return result;
            }

            GfVec3d normal(0.0);
            for (uint32_t i = 0; i < count; ++i)
            {
                const auto &a = points[face_vertices[begin + i]];
                const auto &b = points[face_vertices[begin + (i + 1u) % count]];
                normal[0] += (double(a[1]) - b[1]) * (double(a[2]) + b[2]);
                normal[1] += (double(a[2]) - b[2]) * (double(a[0]) + b[0]);
                normal[2] += (double(a[0]) - b[0]) * (double(a[1]) + b[1]);
            }
            int dropAxis = 0;
            if (std::abs(normal[1]) > std::abs(normal[dropAxis])) dropAxis = 1;
            if (std::abs(normal[2]) > std::abs(normal[dropAxis])) dropAxis = 2;
            if (std::abs(normal[dropAxis]) < 1.e-12)
                throw std::runtime_error("USD mesh contains a degenerate polygon");

            std::vector<Vec2> projected(count);
            for (uint32_t i = 0; i < count; ++i)
            {
                const auto &p = points[face_vertices[begin + i]];
                if (dropAxis == 0) projected[i] = {p[1], p[2]};
                else if (dropAxis == 1) projected[i] = {p[0], p[2]};
                else projected[i] = {p[0], p[1]};
            }

            auto cross = [](Vec2 a, Vec2 b, Vec2 c) {
                return (b.x - a.x) * (c.y - a.y) -
                       (b.y - a.y) * (c.x - a.x);
            };
            double area = 0.0;
            for (uint32_t i = 0; i < count; ++i)
            {
                const auto &a = projected[i];
                const auto &b = projected[(i + 1u) % count];
                area += a.x * b.y - b.x * a.y;
            }
            if (std::abs(area) < 1.e-12)
                throw std::runtime_error("USD mesh contains a zero-area polygon");
            const double winding = area > 0.0 ? 1.0 : -1.0;

            std::vector<uint32_t> remaining(count);
            for (uint32_t i = 0; i < count; ++i) remaining[i] = i;
            auto inside_triangle = [&](Vec2 p, Vec2 a, Vec2 b, Vec2 c) {
                constexpr double epsilon = 1.e-10;
                const double ab = winding * cross(a, b, p);
                const double bc = winding * cross(b, c, p);
                const double ca = winding * cross(c, a, p);
                return ab >= -epsilon && bc >= -epsilon && ca >= -epsilon;
            };

            while (remaining.size() > 3u)
            {
                bool clipped = false;
                for (size_t i = 0; i < remaining.size(); ++i)
                {
                    const uint32_t prev = remaining[(i + remaining.size() - 1u) % remaining.size()];
                    const uint32_t curr = remaining[i];
                    const uint32_t next = remaining[(i + 1u) % remaining.size()];
                    if (winding * cross(projected[prev], projected[curr], projected[next]) <= 1.e-10)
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

                    result.push_back({begin + prev, begin + curr, begin + next});
                    remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(i));
                    clipped = true;
                    break;
                }
                if (!clipped)
                    throw std::runtime_error(
                        "USD polygon cannot be triangulated (it may be self-intersecting)");
            }
            result.push_back({begin + remaining[0], begin + remaining[1], begin + remaining[2]});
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
            std::unordered_map<uint32_t, MeshBuilder> builders;
            uint32_t faceCornerOffset = 0u;
            for (uint32_t face = 0; face < faceCounts.size(); ++face)
            {
                const uint32_t count = static_cast<uint32_t>(faceCounts[face]);
                if (!holes.contains(face))
                {
                    auto triangles = triangulate_polygon(
                        points, faceVertices, faceCornerOffset, count);
                    auto &builder = builders[faceMaterials[face]];
                    builder.mesh.material_id = faceMaterials[face];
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
                meshIds.push_back(static_cast<uint32_t>(data.meshes.size()));
                data.meshes.emplace_back(std::move(builder.mesh));
            }
            meshCache.emplace(path, meshIds);
            return meshIds;
        }

        static std::array<float, 16> to_nanite_matrix(const GfMatrix4d &matrix)
        {
            std::array<float, 16> result{};
            for (size_t column = 0; column < 4u; ++column)
                for (size_t row = 0; row < 4u; ++row)
                    result[column * 4u + row] = static_cast<float>(matrix[column][row]);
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
            const GfMatrix4d &transform)
        {
            const auto packed = to_nanite_matrix(transform);
            for (uint32_t meshId : meshIds)
                data.instances.push_back({meshId, packed, 64.0f});
        }

        static scene::Data import_stage(const UsdStageRefPtr &stage)
        {
            scene::Data data;
            data.materials.emplace_back(); // Stable fallback material at index zero.
            std::unordered_map<std::string, uint32_t> materialCache;
            materialCache.emplace(std::string{}, 0u);
            std::unordered_map<std::string, std::vector<uint32_t>> meshCache;
            const GfMatrix4d conversion = scene_conversion(stage);
            UsdGeomXformCache xforms(UsdTimeCode::Default());

            std::vector<UsdGeomPointInstancer> pointInstancers;
            std::unordered_set<std::string> pointPrototypeRoots;
            for (const UsdPrim &prim : UsdPrimRange(
                     stage->GetPseudoRoot(), UsdTraverseInstanceProxies()))
            {
                UsdGeomPointInstancer instancer(prim);
                if (!instancer) continue;
                pointInstancers.emplace_back(instancer);
                SdfPathVector prototypes;
                instancer.GetPrototypesRel().GetTargets(&prototypes);
                for (const auto &path : prototypes)
                    pointPrototypeRoots.insert(path.GetString());
            }

            for (const UsdPrim &prim : UsdPrimRange(
                     stage->GetPseudoRoot(), UsdTraverseInstanceProxies()))
            {
                UsdGeomMesh mesh(prim);
                if (!mesh) continue;
                bool isPointPrototype = false;
                for (const auto &root : pointPrototypeRoots)
                {
                    if (prim.GetPath().HasPrefix(SdfPath(root)))
                    {
                        isPointPrototype = true;
                        break;
                    }
                }
                if (isPointPrototype) continue;

                UsdPrim sourcePrim = prim.IsInstanceProxy() ? prim.GetPrimInPrototype() : prim;
                UsdGeomMesh sourceMesh(sourcePrim);
                if (!sourceMesh)
                    throw std::runtime_error("USD instance proxy has no source mesh: " +
                                             prim.GetPath().GetString());
                auto meshIds = import_mesh(sourceMesh, data, materialCache, meshCache);
                add_instance(data, meshIds,
                    xforms.GetLocalToWorldTransform(prim) * conversion);
            }

            for (const auto &instancer : pointInstancers)
            {
                VtIntArray protoIndices;
                if (!instancer.GetProtoIndicesAttr().Get(
                        &protoIndices, UsdTimeCode::Default()))
                    throw std::runtime_error("USD PointInstancer is missing protoIndices: " +
                                             instancer.GetPath().GetString());
                VtArray<GfMatrix4d> instanceTransforms;
                if (!instancer.ComputeInstanceTransformsAtTime(
                        &instanceTransforms, UsdTimeCode::Default(), UsdTimeCode::Default(),
                        UsdGeomPointInstancer::IncludeProtoXform,
                        UsdGeomPointInstancer::IgnoreMask))
                    throw std::runtime_error("Could not evaluate USD PointInstancer transforms: " +
                                             instancer.GetPath().GetString());
                if (instanceTransforms.size() != protoIndices.size())
                    throw std::runtime_error("USD PointInstancer transform count mismatch: " +
                                             instancer.GetPath().GetString());
                const auto mask = instancer.ComputeMaskAtTime(UsdTimeCode::Default());
                if (!mask.empty() && mask.size() != protoIndices.size())
                    throw std::runtime_error("USD PointInstancer mask count mismatch: " +
                                             instancer.GetPath().GetString());
                SdfPathVector prototypePaths;
                instancer.GetPrototypesRel().GetTargets(&prototypePaths);
                std::vector<std::vector<std::pair<std::vector<uint32_t>, GfMatrix4d>>> prototypes;
                prototypes.resize(prototypePaths.size());
                for (size_t prototypeIndex = 0; prototypeIndex < prototypePaths.size(); ++prototypeIndex)
                {
                    UsdPrim root = stage->GetPrimAtPath(prototypePaths[prototypeIndex]);
                    if (!root)
                        throw std::runtime_error("USD PointInstancer prototype is missing: " +
                                                 prototypePaths[prototypeIndex].GetString());
                    for (const UsdPrim &prim : UsdPrimRange(root, UsdTraverseInstanceProxies()))
                    {
                        UsdGeomMesh mesh(prim);
                        if (!mesh) continue;
                        UsdPrim sourcePrim = prim.IsInstanceProxy() ? prim.GetPrimInPrototype() : prim;
                        UsdGeomMesh sourceMesh(sourcePrim);
                        auto meshIds = import_mesh(sourceMesh, data, materialCache, meshCache);
                        bool resets = false;
                        GfMatrix4d relative = xforms.ComputeRelativeTransform(prim, root, &resets);
                        prototypes[prototypeIndex].emplace_back(std::move(meshIds), relative);
                    }
                }

                const GfMatrix4d instancerWorld =
                    xforms.GetLocalToWorldTransform(instancer.GetPrim());
                for (size_t i = 0; i < protoIndices.size(); ++i)
                {
                    if (!mask.empty() && !mask[i]) continue;
                    const int prototypeIndex = protoIndices[i];
                    if (prototypeIndex < 0 ||
                        static_cast<size_t>(prototypeIndex) >= prototypes.size())
                        throw std::runtime_error("USD PointInstancer protoIndex is out of range: " +
                                                 instancer.GetPath().GetString());
                    for (const auto &[meshIds, relative] : prototypes[prototypeIndex])
                        add_instance(data, meshIds,
                            relative * instanceTransforms[i] * instancerWorld * conversion);
                }
            }

            if (data.meshes.empty() || data.instances.empty())
                throw std::runtime_error("USD stage contains no supported UsdGeomMesh instances");
            return data;
        }
    }

    static void register_usd_plugins(const char *executable)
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

    static Scene load_scene(const char *path)
    {
        if (!path || !*path) throw std::runtime_error("A USD scene path is required");
        const std::filesystem::path file(path);
        std::string extension = file.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (extension == ".glb" || extension == ".gltf")
            throw std::runtime_error(
                "GLB is an interchange format. Convert the scene to USD before runtime loading.");

        // This first importer intentionally loads the composed stage in full;
        // Nanite's geometry pages then stream from CPU storage to GPU residency.
        // USD payload-to-Nanite asynchronous streaming is a separate follow-up.
        UsdStageRefPtr stage = UsdStage::Open(
            std::filesystem::absolute(file).string(), UsdStage::LoadAll);
        if (!stage)
            throw std::runtime_error("OpenUSD could not open scene: " + file.string());
        return Scene(usd_detail::import_stage(stage));
    }
}
