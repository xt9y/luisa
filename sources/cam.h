#pragma once
#include <algorithm>
#include <cmath>
#include <imgui.h>
#include <nanite.h>

inline float dot3(luisa::compute::float3 a, luisa::compute::float3 b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

inline luisa::compute::float3 cross3(luisa::compute::float3 a, luisa::compute::float3 b)
{
    return luisa::make_float3(
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x
    );
}

inline luisa::compute::float3 norm(luisa::compute::float3 a)
{
    return a / std::sqrt(std::max(dot3(a, a), 1.e-30f));
}

struct Camera {
    luisa::compute::float3 pos;
    luisa::compute::float3 center;

    float radius;
    float yaw = 0.f;
    float pitch = 0.f;

    explicit Camera(const nanite_scene_info &s)
    {
        auto lo = luisa::make_float3(s.bounds_min[0], s.bounds_min[1], s.bounds_min[2]);
        auto hi = luisa::make_float3(s.bounds_max[0], s.bounds_max[1], s.bounds_max[2]);
        center = (lo + hi) * .5f;

        const float scene_radius = std::sqrt(dot3(hi-lo, hi-lo)) * .5f;
        radius = std::max(std::min(scene_radius, 32.f), .01f);

        pos = center + luisa::make_float3(
            0.f, radius * .1f, radius * 1.6f
        );

        pitch = -std::atan2(.1f, 1.6f);
    }

    luisa::compute::float3 forward() const
    {
        return luisa::make_float3(
            std::sin(yaw) * std::cos(pitch),
            std::sin(pitch),
            -std::cos(yaw) * std::cos(pitch)
        );
    }

    luisa::compute::float3 right() const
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

        if (io.WantTextInput) return;

        float speed = radius * .35f * std::clamp(io.DeltaTime, 0.f, .1f) * (io.KeyShift ? 4.f : 1.f);

        if (ImGui::IsKeyDown(ImGuiKey_W)) pos += forward()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_S)) pos -= forward()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_D)) pos += right()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_A)) pos -= right()*speed;
    }

    static bool same_view(const nanite_camera &a, const nanite_camera &b)
    {
        for (int i = 0; i < 3; ++i)
            if (a.position[i] != b.position[i] || a.forward[i] != b.forward[i] ||
                a.right[i] != b.right[i] || a.up[i] != b.up[i] ||
                a.render_center[i] != b.render_center[i] || a.render_axes[i] != b.render_axes[i])
                return false;
        return a.near_plane == b.near_plane && a.tan_half_fov_y == b.tan_half_fov_y &&
            a.debug_render_cells == b.debug_render_cells &&
            a.debug_visibility_flags == b.debug_visibility_flags;
    }

    nanite_camera view() const
    {
        auto f = forward();
        auto r = right();
        auto u = cross3(r, f);

        return {
            {pos.x, pos.y, pos.z}, 
            {f.x, f.y, f.z}, 
            {r.x, r.y, r.z}, 
            {u.x, u.y, u.z},
            // The former very small near plane spent most of D32's
            // precision on empty space close to the eye. Keep the existing
            // forward-depth raster convention with a practical near clip.
            std::max(radius * .001f, .0001f),
            .577350269f
        };
    }
};
