#pragma once

#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace loading {
    using Clock = std::chrono::steady_clock;
    using Cell = std::pair<int64_t, int64_t>;
    struct Counts {
        uint64_t discovered{}, compiled{};
        bool published{}, hinted{};
    };
    struct Snapshot {
        std::string phase = "Opening USD stage";
        uint64_t done{}, total{}, detail_done{}, detail_total{};
        uint64_t discovered{}, compiled{};
        std::map<Cell, Counts> cells;
        bool published{};
        bool failed{}, discovery_complete{};
    };
    inline double memory_mib() {
#if defined(__APPLE__)
        task_vm_info_data_t info{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
            return double(info.phys_footprint) / 1048576.0;
#endif
        return -1.0;
    }
    class Progress {
        mutable std::mutex mutex;
        Snapshot live;
        Clock::time_point started = Clock::now(), last_log = started, stopped{};
        float size;
    public:
        explicit Progress(float cell_size, const Snapshot *previous = nullptr) : size(cell_size) {
            if (previous) for (const auto &[cell, n] : previous->cells)
                if (n.published) live.cells[cell].published = true;
        }
        void report(const char *phase, uint64_t done = 0, uint64_t total = 0,
                    uint64_t detail_done = 0, uint64_t detail_total = 0) {
            std::lock_guard lock(mutex);
            const bool changed = live.phase != phase;
            live.phase = phase;
            live.done = done;
            live.total = total;
            live.detail_done = detail_done;
            live.detail_total = detail_total;
            const auto now = Clock::now();
            // USD point instancers alternate between three phases hundreds
            // of times in a single frame of progress. Logging each switch
            // floods the terminal without providing new information.
            const bool finished = total != 0u && done == total;
            if ((changed && now - last_log >= std::chrono::seconds(1)) ||
                now - last_log >= std::chrono::seconds(5) ||
                (changed && finished)) {
                std::fprintf(stderr, "[load] %s: %llu/%llu; placements %llu; %.1f s; memory %.1f MiB\n",
                    phase, (unsigned long long)done, (unsigned long long)total,
                    (unsigned long long)live.compiled,
                    std::chrono::duration<double>(now - started).count(), memory_mib());
                last_log = now;
            }
        }
        void placement(double x, double z, unsigned event) {
            // Match the float transform and floor-based Nanite ownership.
            const double cx = std::floor(double(float(x)) / size);
            const double cz = std::floor(double(float(z)) / size);
            if (!std::isfinite(cx) || !std::isfinite(cz) ||
                std::abs(cx) > 1073741824. || std::abs(cz) > 1073741824.) return;
            std::lock_guard lock(mutex);
            const Cell cell{int64_t(cx), int64_t(cz)};
            auto &n = live.cells[cell];
            if (event == 3) { n.hinted = true; return; }
            if (event == 0) { ++n.discovered; ++live.discovered; }
            else if (event == 1) { ++n.compiled; ++live.compiled; }
            else if (n.discovered > n.compiled) {
                --n.discovered; --live.discovered;
                if (!n.discovered && !n.published && !n.hinted) live.cells.erase(cell);
            }
        }
        void finish_discovery() {
            std::lock_guard lock(mutex);
            live.discovery_complete = true;
            for (auto it = live.cells.begin(); it != live.cells.end();) {
                it->second.hinted = false;
                if (!it->second.discovered && !it->second.published) it = live.cells.erase(it);
                else ++it;
            }
        }
        void publish(const std::vector<Cell> &occupied) {
            std::lock_guard lock(mutex);
            // Use the committed Nanite registry as the final source of truth.
            std::map<Cell, Counts> exact;
            for (const auto &cell : occupied) {
                auto found = live.cells.find(cell);
                if (found != live.cells.end()) exact[cell] = found->second;
                auto &n = exact[cell];
                n.published = true; n.hinted = false;
            }
            live.cells.swap(exact);
            stopped = Clock::now();
            live.published = true;
            live.phase = "Ready";
            live.done = live.total = 1;
            live.detail_done = live.detail_total = 0;
        }
        void fail(const std::string &message) {
            std::lock_guard lock(mutex);
            live.failed = true;
            stopped = Clock::now();
            live.phase = message;
        }
        Snapshot snapshot() const {
            std::lock_guard lock(mutex);
            return live;
        }
        double elapsed() const {
            std::lock_guard lock(mutex);
            return std::chrono::duration<double>((stopped == Clock::time_point{} ? Clock::now() : stopped) - started).count();
        }
    };
    inline void draw(const Snapshot &s, double elapsed, float size,
                     double player_x, double player_z) {
        ImGui::TextWrapped("%s", s.phase.c_str());
        const float fraction = s.total ? float(double(s.done) / double(s.total)) : 0.f;
        char label[96];
        if (s.total) std::snprintf(label, sizeof(label), "%llu / %llu work units",
            (unsigned long long)s.done, (unsigned long long)s.total);
        else std::snprintf(label, sizeof(label), "%s", s.failed ? "Failed" : "Working (total not known)");
        ImGui::ProgressBar(std::clamp(fraction, 0.f, 1.f), ImVec2(-1, 0), label);
        if (s.detail_total) {
            std::snprintf(label, sizeof(label), "%llu / %llu point candidates",
                (unsigned long long)s.detail_done, (unsigned long long)s.detail_total);
            ImGui::ProgressBar(std::clamp(float(double(s.detail_done) / double(s.detail_total)), 0.f, 1.f),
                ImVec2(-1, 0), label);
        }
        ImGui::Text("Placements imported: %llu", (unsigned long long)s.compiled);
        const double memory = memory_mib();
        if (memory >= 0.) ImGui::Text("Elapsed %.1f s | RAM footprint %.0f MiB", elapsed, memory);
        else ImGui::Text("Elapsed %.1f s", elapsed);
        if (s.cells.empty()) {
            ImGui::TextDisabled("No occupied cells discovered yet");
            return;
        }
        size_t active = 0, cpu = 0, pending = 0, estimated = 0;
        int64_t xmin = s.cells.begin()->first.first, xmax = xmin;
        int64_t zmin = s.cells.begin()->first.second, zmax = zmin;
        for (const auto &[cell, n] : s.cells) {
            xmin = std::min(xmin, cell.first); xmax = std::max(xmax, cell.first);
            zmin = std::min(zmin, cell.second); zmax = std::max(zmax, cell.second);
            active += n.published;
            cpu += !n.published && n.compiled && n.compiled == n.discovered;
            pending += n.discovered > n.compiled;
            estimated += n.hinted && !n.discovered && !n.published;
        }
        ImGui::Text("Occupied columns: %zu | active: %zu", s.cells.size(), active);
        ImGui::Text("CPU staged: %zu | importing: %zu | estimated: %zu", cpu, pending, estimated);
        ImGui::TextDisabled("Dark green: CPU compiled | bright green: published");
        ImGui::TextDisabled("Gray: estimated | amber: importing | white: player");
        ImGui::TextDisabled("Placement-owner columns, not intersecting triangle bounds.");
        if (!s.discovery_complete && !s.published)
            ImGui::TextDisabled("CPU status covers placements discovered so far.");
        const int64_t stride = std::max<int64_t>(1, (std::max(xmax-xmin, zmax-zmin)+95)/96);
        const int w = int((xmax-xmin)/stride+1), h = int((zmax-zmin)/stride+1);
        struct Bin { unsigned count{}, active{}, ready{}, importing{}; };
        std::vector<Bin> bins(size_t(w)*size_t(h));
        for (const auto &[cell,n] : s.cells) {
            auto &b = bins[size_t((cell.second-zmin)/stride)*size_t(w)+size_t((cell.first-xmin)/stride)];
            ++b.count;
            b.active += n.published && n.discovered == n.compiled;
            b.ready += !n.published && n.compiled == n.discovered && n.compiled != 0;
            b.importing += n.discovered > n.compiled;
        }
        const float width = std::max(80.f, ImGui::GetContentRegionAvail().x);
        const float height = std::min(300.f, std::max(110.f, width));
        const float pixel = std::min(width/float(w), height/float(h));
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        auto *draw = ImGui::GetWindowDrawList();
        const float ox = origin.x+(width-float(w)*pixel)*.5f;
        const float oy = origin.y+(height-float(h)*pixel)*.5f;
        draw->AddRectFilled(origin, ImVec2(origin.x+width, origin.y+height), IM_COL32(19,23,29,255), 4.f);
        for (int z=0;z<h;++z) for (int x=0;x<w;++x) {
            const auto &b = bins[size_t(z)*size_t(w)+size_t(x)];
            if (!b.count) continue;
            const ImU32 color = b.active==b.count ? IM_COL32(72,215,112,255)
                : b.ready+b.active>=b.count ? IM_COL32(34,125,72,255)
                : b.importing || b.ready || b.active ? IM_COL32(213,157,57,255)
                : IM_COL32(82,91,105,255);
            const float gap = pixel>=4.f ? .6f : 0.f;
            draw->AddRectFilled(ImVec2(ox+x*pixel,oy+z*pixel),
                ImVec2(ox+(x+1)*pixel-gap,oy+(z+1)*pixel-gap),color);
        }
        const double px = std::floor(player_x/size), pz = std::floor(player_z/size);
        if (px>=xmin && px<=xmax && pz>=zmin && pz<=zmax) {
            const float x=ox+float((int64_t(px)-xmin)/stride)*pixel+pixel*.5f;
            const float z=oy+float((int64_t(pz)-zmin)/stride)*pixel+pixel*.5f;
            draw->AddCircleFilled(ImVec2(x,z),std::max(2.f,pixel*.38f),IM_COL32_WHITE);
        }
        ImGui::Dummy(ImVec2(width,height));
        if (ImGui::IsItemHovered()) {
            const auto mouse = ImGui::GetMousePos();
            const int x = int(std::floor((mouse.x-ox)/pixel)), z = int(std::floor((mouse.y-oy)/pixel));
            if (x >= 0 && x < w && z >= 0 && z < h) {
                const auto &b = bins[size_t(z)*size_t(w)+size_t(x)];
                ImGui::BeginTooltip();
                ImGui::Text("Chunk X %lld | Z %lld", (long long)(xmin+x*stride), (long long)(zmin+z*stride));
                ImGui::Text("Columns: %u | active: %u | CPU staged: %u", b.count, b.active, b.ready);
                ImGui::Text("Importing: %u", b.importing);
                ImGui::EndTooltip();
            }
        }
        ImGui::TextDisabled("X %lld..%lld | Z %lld..%lld | %lld cell(s)/tile",
            (long long)xmin,(long long)xmax,(long long)zmin,(long long)zmax,(long long)stride);
    }
}
