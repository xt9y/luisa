#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <vector>

namespace world_chunks {
    struct Cancelled : std::exception {
        const char *what() const noexcept override { return "Chunk request superseded"; }
    };
    struct Cell {
        int64_t x{}, z{};
        bool operator==(const Cell &) const = default;
    };
    inline uint64_t ring(Cell a, Cell b) {
        return uint64_t(std::max(std::abs(a.x - b.x), std::abs(a.z - b.z)));
    }
    struct Window {
        Cell cell{};
        uint32_t radius{};
        bool operator==(const Window &) const = default;
        uint64_t count() const {
            const uint64_t side = 2ull * radius + 1ull;
            return side * side;
        }
        bool contains(Cell other) const {
            return ring(cell, other) <= radius;
        }
        bool covers(Window other) const {
            return ring(cell, other.cell) + other.radius <= radius;
        }
    };
    // Coverage is monotone: a new snapshot must contain every previous
    // cell. Camera movement changes detail, not whether geometry exists.
    inline Window unite(Window a, Window b) {
        const int64_t lo_x = std::min(a.cell.x - int64_t(a.radius), b.cell.x - int64_t(b.radius));
        const int64_t hi_x = std::max(a.cell.x + int64_t(a.radius), b.cell.x + int64_t(b.radius));
        const int64_t lo_z = std::min(a.cell.z - int64_t(a.radius), b.cell.z - int64_t(b.radius));
        const int64_t hi_z = std::max(a.cell.z + int64_t(a.radius), b.cell.z + int64_t(b.radius));
        const uint64_t radius = uint64_t(std::max(hi_x - lo_x, hi_z - lo_z) + 1) / 2u;
        if (radius > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("World coverage exceeds chunk index range");
        return {{lo_x + (hi_x - lo_x) / 2, lo_z + (hi_z - lo_z) / 2}, uint32_t(radius)};
    }
    inline Window next_window(Window resident, Cell player, uint32_t limit) {
        const uint32_t near_radius = std::min(2u, limit);
        const uint32_t guard = std::min(4u, limit);
        if (!resident.contains(player))
            return unite(resident, {player, near_radius});
        if (resident.radius >= 1u && !resident.covers({player, std::min(1u, limit)}))
            return unite(resident, {player, near_radius});
        // First present c0, c1 and c2 in order. Thereafter use larger
        // batches to avoid dozens of world-sized renderer recreations.
        if (resident.radius < limit) {
            const uint32_t step = resident.radius < 2u ? 1u : std::max(1u, resident.radius / 2u);
            const uint32_t radius = resident.radius + std::min(step, limit - resident.radius);
            Window grown{resident.cell, radius};
            if (resident.radius >= 2u && !grown.covers({player, guard}))
                return unite(grown, {player, guard});
            return grown;
        }
        // The configured limit bounds proactive expansion, not already
        // published coverage. Crossing it must not delete visible objects.
        if (!resident.covers({player, near_radius}))
            return unite(resident, {player, near_radius});
        return resident;
    }
    inline bool can_publish(Window resident, Window candidate, Cell, uint32_t) {
        return candidate != resident && candidate.covers(resident);
    }
    // Fixed-size player-centered working set with a large prefetch margin.
    // Do not recenter on every cell boundary or accumulate all visited cells.
    inline Window next_bounded_window(Window resident, Cell player, uint32_t radius) {
        const uint32_t guard = std::min(radius, std::max(2u, radius / 2u));
        if (resident.radius == radius && resident.covers({player, guard}))
            return resident;
        return {player, radius};
    }
    inline bool can_publish_bounded(Window resident, Window candidate, Cell player) {
        if (candidate == resident) return false;
        const uint32_t guard = std::min(2u, candidate.radius);
        // Keep the active snapshot until the replacement covers the player.
        // On rapid movement discard stale work, not the current geometry.
        return candidate.covers({player, guard}) ||
            (!resident.contains(player) && candidate.contains(player));
    }
    inline Cell cell_at(double x, double z, double size) {
        auto axis = [size](double value) -> int64_t {
            const double n = std::floor(value / size);
            if (!std::isfinite(n) || std::abs(n) > 1073741824.)
                throw std::runtime_error("World chunk coordinate out of range");
            return static_cast<int64_t>(n);
        };
        if (!std::isfinite(size) || size <= 0.)
            throw std::runtime_error("Invalid world chunk size");
        return {axis(x), axis(z)};
    }
    inline std::array<double, 2> center(Cell cell, double size) {
        return {(double(cell.x) + .5) * size, (double(cell.z) + .5) * size};
    }
    inline double half_width(Window w, double size) {
        return (double(w.radius) + .5) * size;
    }
    inline uint64_t overlap(Window a, Window b) {
        const auto axis = [](int64_t a, int64_t b, uint32_t ra, uint32_t rb) {
            const int64_t lo = std::max(a - int64_t(ra), b - int64_t(rb));
            const int64_t hi = std::min(a + int64_t(ra), b + int64_t(rb));
            return uint64_t(std::max<int64_t>(0, hi - lo + 1));
        };
        return axis(a.cell.x, b.cell.x, a.radius, b.radius) *
               axis(a.cell.z, b.cell.z, a.radius, b.radius);
    }
    // A compact CPU index contains only point IDs and horizontal cell keys.
    // Large or unknown bounds remain in a conservative side list. No
    // triangles or expanded transforms are stored here.
    struct PointBound {
        double x{}, z{}, reach{};
    };
    class PointIndex {
        struct Entry {
            int32_t x{}, z{};
            uint32_t id{};
        };
        static constexpr double bin_size = 16.;
        static constexpr double large_reach = 64.;
        std::vector<Entry> _entries;
        std::vector<uint32_t> _large;
        double _max_reach{};
        static bool coordinate(double v, int32_t &out) {
            const double n = std::floor(v / bin_size);
            if (!std::isfinite(n) || n < double(std::numeric_limits<int32_t>::min()) ||
                n > double(std::numeric_limits<int32_t>::max())) return false;
            out = static_cast<int32_t>(n);
            return true;
        }
        static bool less(const Entry &a, const Entry &b) {
            return a.x < b.x || (a.x == b.x && a.z < b.z);
        }
    public:
        template<class F>
        explicit PointIndex(uint32_t count, F bound) {
            _entries.reserve(count);
            for (uint32_t id = 0; id < count; ++id) {
                const auto p = bound(id);
                int32_t x{}, z{};
                if (!std::isfinite(p.reach) || p.reach < 0. || p.reach > large_reach ||
                    !coordinate(p.x, x) || !coordinate(p.z, z)) {
                    _large.push_back(id);
                    continue;
                }
                _max_reach = std::max(_max_reach, p.reach);
                _entries.push_back({x, z, id});
            }
            std::sort(_entries.begin(), _entries.end(), less);
        }
        template<class F>
        void query(double x, double z, double radius, F emit) const {
            int32_t minx{}, maxx{}, minz{}, maxz{};
            const double reach = radius + _max_reach;
            if (!coordinate(x - reach, minx) || !coordinate(x + reach, maxx) ||
                !coordinate(z - reach, minz) || !coordinate(z + reach, maxz)) {
                for (const auto &entry : _entries) emit(entry.id);
            } else if (int64_t(maxx) - minx < 4096) {
                for (int64_t cx = minx; cx <= maxx; ++cx) {
                    auto it = std::lower_bound(_entries.begin(), _entries.end(),
                        Entry{int32_t(cx), minz, 0u}, less);
                    for (; it != _entries.end() && it->x == cx && it->z <= maxz; ++it)
                        emit(it->id);
                }
            } else {
                auto it = std::lower_bound(_entries.begin(), _entries.end(),
                    Entry{minx, std::numeric_limits<int32_t>::min(), 0u}, less);
                for (; it != _entries.end() && it->x <= maxx; ++it)
                    if (it->z >= minz && it->z <= maxz) emit(it->id);
            }
            for (auto id : _large) emit(id);
        }
    };
    inline void validate() {
        auto check = [](bool b) {
            if (!b) throw std::runtime_error("World chunk grid validation failed");
        };
        check(cell_at(0., 0., 8.) == Cell{0, 0});
        check(cell_at(-.001, -8., 8.) == Cell{-1, -1});
        check(cell_at(8., -8.001, 8.) == Cell{1, -2});
        check(cell_at(7.999, 7.999, 8.) == Cell{0, 0});
        Window a{{0, 0}, 2}, b{{1, 0}, 2}, diagonal{{1, 1}, 2};
        check(a.count() == 25 && overlap(a, b) == 20);
        check(overlap(a, diagonal) == 16);
        check(overlap(a, {{10, -10}, 2}) == 0);
        check(overlap(a, {{0, 0}, 0}) == 1);
        check(overlap(a, a) == a.count());
        check(ring({0, 0}, {-2, 1}) == 2);
        check(next_window({{0, 0}, 0}, {0, 0}, 8) == Window{{0, 0}, 1});
        check(next_window({{0, 0}, 1}, {0, 0}, 8) == Window{{0, 0}, 2});
        check(next_window({{0, 0}, 2}, {0, 0}, 8).covers({{0, 0}, 2}));
        check(next_window({{0, 0}, 8}, {1, 1}, 8) == Window{{0, 0}, 8});
        check(next_window({{0, 0}, 8}, {20, 0}, 8).covers({{0, 0}, 8}));
        check(can_publish({{0, 0}, 2}, {{0, 0}, 3}, {20, 0}, 8));
        check(!can_publish({{0, 0}, 2}, {{-2, 0}, 1}, {1, 0}, 8));
        for (int x = -20; x <= 20; ++x) for (int z = -20; z <= 20; ++z) {
            const Cell player{x, z};
            for (uint32_t radius = 0; radius <= 8; ++radius) {
                Window old{{0, 0}, radius};
                Window next = next_window(old, player, 8);
                check(next.covers(old));
                check(next.contains(player));
                check(next == old || can_publish(old, next, player, 8));
            }
        }
        check(center({-1, 0}, 8.)[0] == -4.);
        check(half_width(a, 8.) == 20.);
        const std::array<PointBound, 6> points{{
            {0., 0., 0.}, {-17., 0., 2.}, {17., 0., 2.},
            {100., 100., 1.}, {1000., 1000., 100.},
            {-1000., -1000., std::numeric_limits<double>::infinity()}}};
        PointIndex index(uint32_t(points.size()), [&](uint32_t id) { return points[id]; });
        std::vector<uint32_t> ids;
        index.query(0., 0., 16., [&](uint32_t id) { ids.push_back(id); });
        std::sort(ids.begin(), ids.end());
        check(ids == std::vector<uint32_t>({0, 1, 2, 4, 5}));
    }
}
