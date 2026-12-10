#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace world_chunks {
    struct Cell {
        int64_t x{}, z{};
        bool operator==(const Cell &) const = default;
    };
    struct Window {
        Cell cell{};
        uint32_t radius{};
        bool operator==(const Window &) const = default;
        uint64_t count() const {
            const uint64_t side = 2ull * radius + 1ull;
            return side * side;
        }
    };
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
        check(center({-1, 0}, 8.)[0] == -4.);
        check(half_width(a, 8.) == 20.);
    }
}
