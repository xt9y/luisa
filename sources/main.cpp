#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include <gst.h>
#include <array>
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#ifndef _WIN32
#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <memory>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#if NANITE_DEBUG_TIMING
#include <chrono>
#include <string>
#endif

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace lcompute = luisa::compute;
using DrawShader = lcompute::Shader2D<lcompute::Image<float>, luisa::float4, luisa::float4,
    luisa::float4, luisa::float4, luisa::float4, luisa::uint2>;

struct Shader {
    const char *name;
    uint32_t mode;
    lcompute::Image<float> viewport_image;
    uint64_t viewport_texture = 0;
    DrawShader viewport_shader;
    bool ready = false;

    void unregister(lcompute::ImGuiWindow *window)
    {
        if (viewport_texture != 0) window->unregister_texture(viewport_texture);
        viewport_texture = 0;
        viewport_shader = DrawShader{};
        viewport_image = lcompute::Image<float>{};
        ready = false;
    }
};

typedef struct Nanite {
    nanite_scene_info info{};
    nanite_config config;
    nanite_renderer *renderer;

} Nanite;

namespace init
{
    luisa::compute::Context *CONTEXT;
    luisa::compute::Device GPU;
    luisa::compute::Stream STREAM;
    luisa::compute::ImGuiWindow::Config CONFIG;
    luisa::compute::ImGuiWindow *WINDOW;

    const char* MODEL_PATH = "Sponza/main_sponza/NewSponza_Main_USD_Yup_003.usda";
    //const char* MODEL_PATH = "../sponza.usdc";
    DrawShader MAIN;
    // Debug pipelines and textures are created only after Begin() returns true.
    Shader SHADERS[] = {
        {"Direct", 1u}, {"Indirect (GST)", 2u}, {"Normals", 3u},
        {"Nanite", 4u}, {"GST surface coverage", 5u}, {"Diffuse albedo", 6u},
        {"Sun visibility", 7u}, {"Depth consistency", 8u},
        {"GST energy", 10u},
        {"GST recovery", 11u}, {"Source correspondence", 12u}, {"GST residual",17u}, {"Solar cache coverage",18u}, {"Surface chart consistency",19u}
    };
    Nanite *NANITE;

#if NANITE_DEBUG_TIMING
    using debug_clock = std::chrono::steady_clock;

    static std::ofstream TIMING_CSV;

    static double elapsed_ms(
        debug_clock::time_point begin, debug_clock::time_point end)
    {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    }

    static void enable_gpu_timeline()
    {
        if (const char *disabled = std::getenv("NANITE_DISABLE_GPU_TIMELINE");
            disabled && disabled[0] != '\0' && disabled[0] != '0')
            return;
#ifdef _WIN32
        _putenv_s("LUISA_VK_GPU_TIMELINE_PATH", "build/nanite-gpu-timing.jsonl");
#else
        setenv("LUISA_VK_GPU_TIMELINE_PATH", "build/nanite-gpu-timing.jsonl", 1);
#endif
    }

    static void timeline_label(const char *name, uint64_t handle)
    {
        std::string query = "vk_timeline_label:shader:" +
            std::to_string(handle) + ":" + name;
        (void)GPU.query(luisa::string_view{query});
    }

    static void timeline_mark(const std::string &name)
    {
        std::string query = "vk_timeline_mark:" + name;
        (void)GPU.query(luisa::string_view{query});
    }
#endif

    static void luisa(char **argv)
    {
        CONTEXT = new luisa::compute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(luisa::compute::StreamTag::GRAPHICS);

    }

    static void imgui()
    {
        CONFIG.size = luisa::compute::make_uint2(1280u, 720u);
        CONFIG.vsync = false;
        CONFIG.resizable = true;
        CONFIG.dpi_aware = false;
        CONFIG.docking = false;
        CONFIG.multi_viewport = false;

        WINDOW = new luisa::compute::ImGuiWindow(
            GPU, STREAM, "Luisa", CONFIG
        );

        // Use the OS work area, preserving title bar, borders and taskbar.
        // Never attach the window to a monitor (exclusive fullscreen).
#ifdef _WIN32
        // GLFW is private to the installed Windows GUI DLL. Maximize our
        // own native window without importing GLFW symbols into the app.
        struct WindowSearch { DWORD pid; HWND window; };
        WindowSearch search{GetCurrentProcessId(), nullptr};
        EnumWindows([](HWND hwnd, LPARAM context) -> BOOL {
            auto &state = *reinterpret_cast<WindowSearch *>(context);
            DWORD pid = 0;
            GetWindowThreadProcessId(hwnd, &pid);
            if (pid != state.pid || !IsWindowVisible(hwnd)) return TRUE;
            wchar_t title[32]{};
            GetWindowTextW(hwnd, title, 32);
            if (lstrcmpW(title, L"Luisa") != 0) return TRUE;
            state.window = hwnd;
            return FALSE;
        }, reinterpret_cast<LPARAM>(&search));
        if (search.window) ShowWindow(search.window, SW_MAXIMIZE);
#else
        glfwMaximizeWindow(WINDOW->handle());
#endif

        WINDOW->with_context([] {
            ImGui::GetIO().ConfigWindowsResizeFromEdges = true;
        });
    }

};

namespace renderer
{
    model::Scene *SCENE;
    nanite_scene_info SCENE_INFO;
    Camera *CAMERA;
    std::unique_ptr<gst::Gpu> GI;

    float sun_intensity = 4.f;
    // The full-resolution geometric gather can exceed Windows' GPU watchdog.
    // Keep the expensive version opt-in for controlled diagnostic captures.
    bool exact_frame = false;
    std::array<float, 3> sun_color{1.f, .95f, .85f};

    // Use the original USD mesh data and instance transforms, never a demo room
    // or the currently visible/simplified Nanite triangles.
    static void build_transport()
    {
        const auto &data = SCENE->source();
        std::vector<gst::Material> materials;
        uint64_t domain_count=0;
        for(const auto &inst:data.instances)domain_count+=data.meshes.at(inst.mesh_id).chart_count;
        materials.reserve(size_t(domain_count));
        const scene::Material default_material{};
        for (const auto &inst : data.instances)
        {
            const auto &mesh=data.meshes.at(inst.mesh_id);
            const auto &m = mesh.material_id < data.materials.size()
                ? data.materials[mesh.material_id] : default_material;
            auto safe = [](float v, float hi) {
                return std::isfinite(v) ? std::clamp(v, 0.f, hi) : 0.f;
            };
            const float diffuse = 1.f - safe(m.metallic, 1.f);
            gst::Material mat{
                luisa::make_float4(
                    safe(m.base_color[0], .98f) * diffuse,
                    safe(m.base_color[1], .98f) * diffuse,
                    safe(m.base_color[2], .98f) * diffuse, 0.f),
                luisa::make_float4(safe(m.emission[0], 1.e6f),
                    safe(m.emission[1], 1.e6f), safe(m.emission[2], 1.e6f), 0.f)
            };
            for(uint32_t chart=0;chart<mesh.chart_count;++chart)materials.push_back(mat);
        }
        auto visit = [&](auto &&emit)
        {
            for (const auto &inst : data.instances)
            {
                if (inst.mesh_id >= data.meshes.size())
                    throw std::runtime_error("GST invalid USD instance");
                const auto &m = data.meshes[inst.mesh_id];
                const size_t vertices = m.positions.size() / 3u;
                const size_t count = m.indices.empty() ? vertices : m.indices.size();
                const auto &a = inst.transform;
                auto position = [&](size_t i)
                {
                    if (i >= vertices) throw std::runtime_error("GST invalid source index");
                    const float *p = m.positions.data() + i * 3u;
                    return gst::V{
                        double(a[0])*p[0]+double(a[4])*p[1]+double(a[8])*p[2]+a[12],
                        double(a[1])*p[0]+double(a[5])*p[1]+double(a[9])*p[2]+a[13],
                        double(a[2])*p[0]+double(a[6])*p[1]+double(a[10])*p[2]+a[14]};
                };
                auto index = [&](size_t i) { return m.indices.empty() ? i : size_t(m.indices[i]); };
                for (size_t i=0; i+2<count; i+=3){
                    size_t ia=index(i),ib=index(i+1),ic=index(i+2);
                    uint32_t chart=m.surface_charts.at(ia);
                    if(m.surface_charts.at(ib)!=chart||m.surface_charts.at(ic)!=chart)
                        throw std::runtime_error("GST original triangle crosses chart");
                    emit(gst::Triangle{position(ia),position(ib),position(ic),inst.domain_base+chart});
                }
            }
        };
        gst::V lo{SCENE_INFO.bounds_min[0], SCENE_INFO.bounds_min[1], SCENE_INFO.bounds_min[2]};
        gst::V hi{SCENE_INFO.bounds_max[0], SCENE_INFO.bounds_max[1], SCENE_INFO.bounds_max[2]};
        auto build_visibility = [&](gst::Visibility &visibility, gst::V origin,
                                    double cell, size_t budget)
        {
            uint64_t vertices=0,triangles=0;
            for(const auto &inst:data.instances){
                const auto &mesh=data.meshes.at(inst.mesh_id);
                const size_t count=mesh.positions.size()/3u;
                vertices+=count;
                triangles+=(mesh.indices.empty()?count:mesh.indices.size())/3u;
            }
            if(!visibility.reserve(vertices,triangles,budget))return false;
            for(const auto &inst:data.instances){
                const auto &mesh=data.meshes.at(inst.mesh_id);
                const size_t count=mesh.positions.size()/3u;
                const uint32_t base=uint32_t(visibility.vertices.size());
                const auto &a=inst.transform;
                for(size_t i=0;i<count;++i){
                    const float *p=mesh.positions.data()+3u*i;
                    gst::V q{
                        double(a[0])*p[0]+double(a[4])*p[1]+double(a[8])*p[2]+a[12],
                        double(a[1])*p[0]+double(a[5])*p[1]+double(a[9])*p[2]+a[13],
                        double(a[2])*p[0]+double(a[6])*p[1]+double(a[10])*p[2]+a[14]};
                    if(!gst::finite(q))throw std::runtime_error("GST nonfinite visibility vertex");
                    visibility.vertices.push_back(gst::vec4(q-origin));
                }
                const size_t indices=mesh.indices.empty()?count:mesh.indices.size();
                auto index=[&](size_t i){
                    const size_t k=mesh.indices.empty()?i:size_t(mesh.indices[i]);
                    if(k>=count)throw std::runtime_error("GST invalid visibility index");
                    return base+uint32_t(k);
                };
                for(size_t i=0;i+2<indices;i+=3)
                    visibility.triangles.push_back(luisa::make_uint4(
                        index(i),index(i+1u),index(i+2u),
                        inst.domain_base+mesh.surface_charts.at(index(i)-base)));
            }
            return visibility.finish(cell);
        };
        gst::Config transport_config;
        if(const char *v=std::getenv("GST_TRANSPORT_RAYS")){
            char *end=nullptr;
            unsigned long long count=std::strtoull(v,&end,10);
            if(end!=v&&*end=='\0'&&count>=6000000ull&&count<=512000000ull)
                transport_config.refinement_ray_budget=uint32_t(count);
        }
        auto enabled=[](const char *name,bool fallback){
            if(const char *v=std::getenv(name))return v[0]!='0';
            return fallback;
        };
        transport_config.physical_correction=enabled("GST_PHYSICAL_CORRECTION",true);
        transport_config.gradient_reconstruction=enabled("GST_GRADIENTS",false);
        transport_config.local_details=enabled("GST_LOCAL_DETAILS",false);
        transport_config.statistical_fit=enabled("GST_STATISTICAL_FIT",true);
        transport_config.adaptive_rays=enabled("GST_ADAPTIVE_RAYS",true);
        transport_config.far_groups=enabled("GST_FAR_GROUPS",true);
        if(const char *v=std::getenv("GST_FIRST_BOUNCE_ONLY");v&&v[0]=='1'){
            transport_config.max_iterations=0u;
            transport_config.local_details=false; // zero iterations disables correction; retain the same base sampling budget
        }
        const auto transport = gst::Transport::build(lo, hi, std::move(materials), visit, build_visibility,transport_config);
        GI = std::make_unique<gst::Gpu>(init::GPU, init::STREAM, transport);
        std::fprintf(stderr, "GST: %.2f MiB device payload (chart P1 diffuse transport)\n",
                     double(GI->device_bytes()) / 1048576.);
    }

    static DrawShader compile_view(uint32_t mode)
    {
        using namespace lcompute;
        const auto vis = nanite_get_buffers(init::NANITE->renderer);
        auto &ids = *static_cast<Buffer<uint32_t> *>(vis.id);
        auto &depth = *static_cast<Buffer<uint32_t> *>(vis.depth);
        auto &clusters = *static_cast<Buffer<luisa::uint4> *>(vis.clusters);
        auto &info = *static_cast<Buffer<luisa::uint4> *>(vis.cluster_info);
        auto &table = *static_cast<Buffer<uint32_t> *>(vis.page_table);
        auto &pool = *static_cast<Buffer<luisa::uint4> *>(vis.page_pool);
        auto &transforms = *static_cast<Buffer<luisa::float4> *>(vis.transforms);
        auto &gi = *GI;
        const bool realtime=!exact_frame;
        // Exact primary diagnostic bypasses the Nanite visibility buffer.
        if(exact_frame&&(mode==0u||mode==1u||mode==2u||mode==13u||mode==14u||mode==15u||mode==16u)){
            return init::GPU.compile<2>([&,vis,mode](ImageFloat image,
                Float4 eye,Float4 fwd,Float4 right,Float4 up,Float4 sun,UInt2 extent){
                UInt2 xy=dispatch_id().xy();
                Float2 output=lcompute::make_float2(cast<float>(extent.x),cast<float>(extent.y));
                Float2 source=lcompute::make_float2(float(vis.width),float(vis.height));
                Float scale=min(output.x/source.x,output.y/source.y);
                Float2 pixel=(lcompute::make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f-(output-source*scale)*.5f)/scale;
                Float3 color=lcompute::make_float3(0.f);
                Float alpha=mode==16u?0.f:1.f;
                if_((pixel.x>=0.f)&(pixel.y>=0.f)&(pixel.x<source.x)&(pixel.y<source.y),[&]{
                    Float sx=2.f*(floor(pixel.x)+.5f)/source.x-1.f;
                    Float sy=1.f-2.f*(floor(pixel.y)+.5f)/source.y;
                    auto h=gi.primary(eye.xyz(),fwd.xyz()+right.xyz()*(sx*right.w)+up.xyz()*(sy*up.w));
                    if_(h.hit,[&]{
                        if(mode==0u||mode==1u||mode==13u||mode==14u)
                            color+=gi.direct(h.position,h.normal,h.normal,h.domain,sun.xyz(),false);
                        if(mode==0u||mode==13u||mode==14u)color+=gi.material_emission(h.domain);
                        if(mode==0u||mode==2u||mode==13u||mode==15u||mode==16u){
                            auto sample=gi.sample_realtime(h.position,h.normal,h.domain,sun.xyz());
                            color+=sample.indirect;
                            if(mode==16u){
                                UInt flags=1u;
                                if_(sample.weight>1.e-8f,[&]{
                                    flags|=2u;
                                    if_(sample.unresolved>.01f,[&]{flags|=4u;});
                                    if_(sample.repaired,[&]{flags|=8u;});
                                    if_(dot(sample.indirect,lcompute::make_float3(1.f))>1.e-6f,[&]{flags|=16u;});
                                });
                                alpha=cast<float>(flags);
                            }
                        }
                    });
                });
                if(mode==0u||mode==1u||mode==2u){
                    color=max(color,lcompute::make_float3(0.f));
                    color=pow(color/(1.f+color),lcompute::make_float3(1.f/2.2f));
                }
                image.write(xy,lcompute::make_float4(color,alpha));
            });
        }

        // mode is a host constant: each debug pipeline contains only its own
        // shading path. Nothing here is compiled for a collapsed debug window.
        return init::GPU.compile<2>([&, vis, mode, realtime](ImageFloat image,
            Float4 eye, Float4 fwd, Float4 right, Float4 up, Float4 sun, UInt2 extent)
        {
            UInt2 xy = dispatch_id().xy();
            Float2 output_size = lcompute::make_float2(cast<float>(extent.x), cast<float>(extent.y));
            Float2 source_size = lcompute::make_float2(float(vis.width), float(vis.height));
            Float scale = min(output_size.x / source_size.x, output_size.y / source_size.y);
            Float2 pixel = (lcompute::make_float2(cast<float>(xy.x), cast<float>(xy.y)) + .5f
                - (output_size - source_size * scale) * .5f) / scale;
            Float3 color = lcompute::make_float3(0.f);
            Float alpha=mode==16u?0.f:1.f;
            if_((pixel.x >= 0.f) & (pixel.y >= 0.f) &
                (pixel.x < source_size.x) & (pixel.y < source_size.y), [&]
            {
                UInt2 vxy = lcompute::make_uint2(cast<uint32_t>(pixel.x), cast<uint32_t>(pixel.y));
                UInt px = vxy.y * vis.width + vxy.x;
                UInt id = ids->read(px);
                if (mode == 8u) {
                    // Magenta: a depth hit exists, but ID resolution failed.
                    Float raw_depth=as<float>(depth->read(px));
                    if_((id==NANITE_INVALID_ID)&(raw_depth>0.f)&(raw_depth<1.e20f),[&]{
                        color=lcompute::make_float3(1.f,0.f,1.f);
                    });
                }
                if_(id != NANITE_INVALID_ID, [&]
                {
                    UInt ci = id / NANITE_CLUSTER_TRIANGLES;
                    UInt4 cluster = clusters->read(ci);
                    if (mode == 4u)
                    {
                        UInt h = cluster.x * 0x9e3779b9u + cluster.y + 1u;
                        h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u;
                        h *= 0x846ca68bu; h ^= h >> 16u;
                        color = lcompute::make_float3(cast<float>(h & 255u),
                            cast<float>((h >> 8u) & 255u), cast<float>((h >> 16u) & 255u)) / 255.f;
                        color = color * .8f + .2f;
                    }
                    else
                    {
                        UInt4 meta = info->read(ci);
                        UInt tri = id % NANITE_CLUSTER_TRIANGLES;
                        UInt slot = table->read(cluster.x);
                        Float z = as<float>(depth->read(px));
                        if_((tri < meta.x) & (slot != NANITE_INVALID_ID) &
                            (z > 0.f) & (z < 1.e20f), [&]
                        {
                            UInt base = (slot + cluster.y) * NANITE_WORDS_PER_CLUSTER;
                            UInt packed = pool->read(base + tri).w;
                            Float4 r0 = transforms->read(meta.y*3u);
                            Float4 r1 = transforms->read(meta.y*3u+1u);
                            Float4 r2 = transforms->read(meta.y*3u+2u);
                            auto vertex_index = [&](uint32_t corner)
                            {
                                return (packed >> (corner*8u)) & 255u;
                            };
                            auto position = [&](uint32_t corner)
                            {
                                UInt4 v = pool->read(base + vertex_index(corner));
                                Float3 p = lcompute::make_float3(as<float>(v.x),as<float>(v.y),as<float>(v.z));
                                return lcompute::make_float3(dot(r0.xyz(),p)+r0.w,
                                    dot(r1.xyz(),p)+r1.w,dot(r2.xyz(),p)+r2.w);
                            };
                            Float3 a = position(0u), b = position(1u), c = position(2u);
                            Float3 cross_n = cross(b-a,c-a);
                            Float n2 = dot(cross_n,cross_n);
                            if_(n2 > 1.e-24f, [&]
                            {
                                // The ID buffer already identifies the actual visible
                                // triangle. Reconstruct the point on that triangle,
                                // not on a potentially mismatched depth sample.
                                Float sx = 2.f*(cast<float>(vxy.x)+.5f)/float(vis.width)-1.f;
                                Float sy = 1.f-2.f*(cast<float>(vxy.y)+.5f)/float(vis.height);
                                Float3 ray = fwd.xyz()+right.xyz()*(sx*right.w)+up.xyz()*(sy*up.w);
                                Float3 geometric = cross_n / sqrt(n2);
                                Float denom = dot(geometric,ray);
                                Float hit_z = z;
                                if_(abs(denom)>1.e-7f,[&]{
                                    Float t=dot(geometric,a-eye.xyz())/denom;
                                    if_((t>0.f)&(t<1.e20f),[&]{hit_z=t;});
                                });
                                Float3 p = eye.xyz()+ray*hit_z;
                                // Rasterization has no face culling. Transport now
                                // represents both opaque sides independently.
                                if_(dot(geometric,ray)>0.f,[&]{geometric=-geometric;});
                                Float3 shading=geometric;
                                // Interpolate stored octahedral vertex normals in
                                // the actual triangle's barycentric coordinates.
                                // Transform normals with the inverse-transpose
                                // (cofactor matrix; orientation aligned below).
                                UInt4 na=pool->read(base+NANITE_CLUSTER_TRIANGLES+vertex_index(0u));
                                UInt4 nb=pool->read(base+NANITE_CLUSTER_TRIANGLES+vertex_index(1u));
                                UInt4 nc=pool->read(base+NANITE_CLUSTER_TRIANGLES+vertex_index(2u));
                                UInt ca=na.w>>2u,cb=nb.w>>2u,cc=nc.w>>2u;
                                Bool chart_consistent=(ca==cb)&(ca==cc);
                                UInt chart=ca;
                                Float bu=clamp(dot(cross(p-a,c-a),cross_n)/n2,0.f,1.f);
                                Float bv=clamp(dot(cross(b-a,p-a),cross_n)/n2,0.f,1.f);
                                Float bw=max(0.f,1.f-bu-bv);
                                if_(!chart_consistent,[&]{
                                    if_((bu>=bw)&(bu>=bv),[&]{chart=cb;})
                                    .else_([&]{if_(bv>=bw,[&]{chart=cc;});});
                                });
                                UInt domain=meta.w+chart;
                                if_(((na.w&nb.w&nc.w)&1u)!=0u,[&]{
                                    auto decode=[&](UInt bits){
                                        Float x=cast<float>(bits&65535u)*(2.f/65535.f)-1.f;
                                        Float y=cast<float>(bits>>16u)*(2.f/65535.f)-1.f;
                                        Float zz=1.f-abs(x)-abs(y);
                                        if_(zz<0.f,[&]{
                                            Float ox=x,oy=y;
                                            x=1.f-abs(oy);y=1.f-abs(ox);
                                            if_(ox<0.f,[&]{x=-x;});
                                            if_(oy<0.f,[&]{y=-y;});
                                        });
                                        return lcompute::make_float3(x,y,zz);
                                    };
                                    Float3 ab=b-a,ac=c-a,ap=p-a;
                                    // Cross-product barycentrics avoid subtracting
                                    // nearly equal Gram-matrix determinants.
                                    Float u=clamp(dot(cross(ap,ac),cross_n)/n2,0.f,1.f);
                                    Float v=clamp(dot(cross(ab,ap),cross_n)/n2,0.f,1.f);
                                    Float w=max(0.f,1.f-u-v);
                                    Float3 local=decode(na.x)*w+decode(nb.x)*u+decode(nc.x)*v;
                                    Float3 world=lcompute::make_float3(
                                        dot(cross(r1.xyz(),r2.xyz()),local),
                                        dot(cross(r2.xyz(),r0.xyz()),local),
                                        dot(cross(r0.xyz(),r1.xyz()),local));
                                    Float len=dot(world,world);
                                    if_(len>1.e-20f,[&]{
                                        world/=sqrt(len);
                                        if_(dot(world,geometric)<0.f,[&]{world=-world;});
                                        // Do not allow a malformed imported normal
                                        // to point through the receiver.
                                        if_(dot(world,geometric)>.05f,[&]{shading=world;});
                                    });
                                });
                                // A mixed-chart LOD triangle cannot identify one
                                // original surface by choosing its largest barycentric.
                                // Resolve the original camera hit instead.
                                if(mode!=19u&&mode!=8u){
                                    if_((!chart_consistent)|(abs(hit_z-z)>max(abs(z)*.001f,1.e-5f)),[&]{
                                        auto h=gi.primary(eye.xyz(),ray);
                                        if_(h.hit,[&]{
                                            p=h.position;geometric=h.normal;shading=h.normal;domain=h.domain;
                                        });
                                    });
                                }
                                if (mode == 3u) color = shading*.5f+.5f;
                                else if (mode == 6u) color = gi.material_rho(domain);
                                else if(mode==18u){
                                    Float coverage=gi.solar_cache_coverage(p,geometric);
                                    color=lcompute::make_float3(1.f-coverage,coverage,0.f);
                                }
                                else if(mode==19u){
                                    color=lcompute::make_float3(.1f,.75f,.2f);
                                    if_(!chart_consistent,[&]{color=lcompute::make_float3(1.f,0.f,1.f);});
                                }
                                else if (mode == 7u) {
                                    gst::Gpu::Receiver receiver{p,geometric,Bool(false)};
                                    if(!realtime)receiver=gi.receiver(p,geometric,domain);
                                    Float shadow=gi.solar_visibility(receiver.position,receiver.normal,receiver.normal,false,realtime);
                                    color=lcompute::make_float3(shadow);
                                }
                                else if (mode == 8u) {
                                    Float error=abs(hit_z-z)/max(abs(z),1.e-5f);
                                    color=lcompute::make_float3(clamp(error*1000.f,0.f,1.f),
                                        1.f-clamp(error*1000.f,0.f,1.f),0.f);
                                }
                                else {
                                    gst::Gpu::Receiver receiver{p,geometric,Bool(false)};
                                    if(!realtime||mode==12u)receiver=gi.receiver(p,geometric,domain);
                                    if (mode == 12u) {
                                        color=lcompute::make_float3(.8f,.04f,.6f);
                                        if_(receiver.mapped,[&]{color=lcompute::make_float3(.08f,.75f,.2f);});
                                    }
                                    else {
                                    // Direct-only view never invokes indirect reconstruction.
                                    if (mode == 1u||mode==14u) {
                                        color=gi.direct(receiver.position,receiver.normal,shading,domain,sun.xyz(),realtime);
                                        if(mode==14u)color+=gi.material_emission(domain);
                                        color=max(color,lcompute::make_float3(0.f));
                                        if(mode==1u)color=pow(color/(1.f+color),lcompute::make_float3(1.f/2.2f));
                                    } else {
                                    auto sample=(realtime||mode==17u)
                                        ?gi.sample_realtime(receiver.position,receiver.normal,domain,sun.xyz(),mode==17u)
                                        :gi.sample(receiver.position,receiver.normal,domain,sun.xyz());
                                    // A zero-weight query from a simplified
                                    // triangle is a correspondence failure, not
                                    // physical darkness. Retry the original hit
                                    // without borrowing from another surface.
                                    if(realtime){
                                        if_(sample.weight<=1.e-8f,[&]{
                                            auto h=gi.primary(eye.xyz(),ray);
                                            if_(h.hit,[&]{
                                                auto corrected=gi.sample_realtime(h.position,h.normal,h.domain,sun.xyz(),mode==17u);
                                                receiver.position=h.position;receiver.normal=h.normal;shading=h.normal;domain=h.domain;
                                                sample.indirect=corrected.indirect;sample.solar=corrected.solar;
                                                sample.emissive=corrected.emissive;sample.weight=corrected.weight;
                                                sample.unresolved=corrected.unresolved;sample.residual=corrected.residual;
                                                sample.gathered=corrected.gathered;sample.repaired=corrected.repaired;
                                            });
                                        });
                                    }
                                    if(mode==17u){
                                        color=lcompute::make_float3(.8f,.04f,.6f);
                                        if_(sample.weight>1.e-8f,[&]{
                                            Float e=clamp(sample.residual*10.f,0.f,1.f);
                                            color=lcompute::make_float3(e,1.f-e,0.f);
                                            if_(sample.repaired,[&]{color=lcompute::make_float3(1.f,.55f,.04f);});
                                        });
                                    }
                                    else if(mode==16u){
                                        // Shared HDR indirect + lossless small integer diagnostic
                                        // mask in alpha. All four debug consumers use this field.
                                        UInt flags=1u;
                                        if_(sample.weight>1.e-8f,[&]{
                                            flags|=2u;
                                            if_(sample.unresolved>.01f,[&]{flags|=4u;});
                                            if_(sample.gathered|sample.repaired,[&]{flags|=8u;});
                                            if_(dot(sample.indirect,lcompute::make_float3(1.f))>1.e-6f,[&]{flags|=16u;});
                                        });
                                        color=sample.indirect;alpha=cast<float>(flags);
                                    }
                                    else if (mode == 5u) {
                                        color=lcompute::make_float3(.8f,.04f,.6f);
                                        if_(sample.weight>1.e-8f,[&]{
                                            color=lcompute::make_float3(.08f,.75f,.2f);
                                            if_(sample.unresolved>.01f,[&]{color=lcompute::make_float3(1.f,.55f,.04f);});
                                        });
                                    }
                                    else if (mode == 11u) {
                                        color=lcompute::make_float3(.8f,.04f,.6f);
                                        if_(sample.weight>1.e-8f,[&]{
                                            color=lcompute::make_float3(.08f,.75f,.2f);
                                            if_(sample.gathered|sample.repaired,[&]{color=lcompute::make_float3(.04f,.7f,1.f);});
                                            if_(sample.unresolved>.01f,[&]{color=lcompute::make_float3(1.f,.55f,.04f);});
                                        });
                                    }
                                    else if (mode == 10u) {
                                        // Magenta: no valid support. Red: valid support
                                        // but effectively zero transported energy.
                                        // Green: valid, nonzero indirect illumination.
                                        color=lcompute::make_float3(1.f,0.f,1.f);
                                        if_(sample.weight>1.e-8f,[&]{
                                            color=lcompute::make_float3(1.f,.04f,.02f);
                                            if_(dot(sample.indirect,lcompute::make_float3(1.f))>1.e-6f,[&]{
                                                color=lcompute::make_float3(.03f,.7f,.08f);
                                            });
                                            if_(sample.unresolved>.01f,[&]{color=lcompute::make_float3(1.f,.55f,.04f);});
                                        });
                                    }
                                    else {
                                        color=lcompute::make_float3(0.f);
                                        if (mode==0u||mode==1u||mode==13u)
                                            color+=gi.direct(receiver.position,receiver.normal,shading,domain,sun.xyz(),realtime);
                                        if (mode==0u||mode==2u||mode==13u||mode==15u) color+=sample.indirect;
                                        if (mode==0u||mode==13u) color+=gi.material_emission(domain);
                                        color=max(color,lcompute::make_float3(0.f));
                                        if(mode!=13u&&mode!=15u)color=pow(color/(1.f+color),lcompute::make_float3(1.f/2.2f));
                                    }
                                    }
                                    }
                                }
                            });
                        });
                    }
                });
            });
            image.write(xy,lcompute::make_float4(color,alpha));
        });
    }

    static void draw(DrawShader &shader, lcompute::Image<float> &image, const nanite_camera &camera)
    {
        const auto vis = nanite_get_buffers(init::NANITE->renderer);
        auto eye = luisa::make_float4(camera.position[0], camera.position[1], camera.position[2], 0.f);
        auto forward = luisa::make_float4(camera.forward[0], camera.forward[1], camera.forward[2], 0.f);
        auto right = luisa::make_float4(camera.right[0], camera.right[1], camera.right[2],
                                      camera.tan_half_fov_y*float(vis.width)/float(vis.height));
        auto up = luisa::make_float4(camera.up[0],camera.up[1],camera.up[2],camera.tan_half_fov_y);
        auto sun = luisa::make_float4(sun_color[0]*sun_intensity,sun_color[1]*sun_intensity,sun_color[2]*sun_intensity,0.f);
        auto extent = image.size();
        if (extent.x && extent.y)
            init::STREAM << shader(image,eye,forward,right,up,sun,extent).dispatch(extent);
    }

    static void background(const nanite_camera &view)
    {
        draw(init::MAIN, init::WINDOW->framebuffer(), view);
    }

    using ReferenceShader=lcompute::Shader2D<lcompute::Image<float>,luisa::float4,luisa::float4,
        luisa::float4,luisa::float4,luisa::float4,luisa::uint2,uint32_t,uint32_t,uint32_t>;
    using MatchedShader=lcompute::Shader2D<lcompute::Image<float>,lcompute::Image<float>,luisa::float4,luisa::float4,
        luisa::float4,luisa::float4,luisa::float4,luisa::uint2,uint32_t>;
    using ErrorShader=lcompute::Shader2D<lcompute::Image<float>,lcompute::Image<float>,lcompute::Image<float>,
        luisa::uint2,float,uint32_t,uint32_t,uint32_t>;
    struct ReferenceViews {
        bool ready=false,diff_ready=false,valid=false,running=false,matched=true,gst_valid=false;
        bool cached_matched=true,matched_ready=false,nanite_ready=false,geometry_ready=false;
        bool exact_direct=false,cached_exact_direct=false,final_gather=false,cached_final_gather=false;
        using GeometryShader=lcompute::Shader2D<lcompute::Image<float>,luisa::float4,luisa::float4,luisa::float4,luisa::float4,luisa::uint2>;
        GeometryShader geometry_shader;
        uint32_t spp=0,diff_spp=0,source_width=0,source_height=0;
        int max_bounces=16,spp_step=1,display_mode=2,error_component=2,error_kind=9,reference_resolution=0;
        bool bounce_mode_initialized=false;
        float gain=1.f,cached_lod=-1.f,cached_gain=-1.f;
        bool inspect_pixels=false;
        std::vector<luisa::float4> pixel_snapshot;
        uint32_t snapshot_spp=0;
        double max_error=0.,relative_mean=0.,relative_p95=0.,changed_percent=0.;
        nanite_camera captured_view{};
        luisa::uint2 extent{};
        std::array<float,20> key{};
        lcompute::Buffer<luisa::float4> mean_direct,mean_indirect,m2,metrics,raw_comparison;
        lcompute::Image<float> preview,gst_direct,gst_indirect,error;
        ReferenceShader trace;
        lcompute::Shader2D<lcompute::Image<float>,luisa::uint2,uint32_t,uint32_t> show_reference;
        MatchedShader matched_shader;
        ErrorShader compare;
        DrawShader direct_shader,indirect_shader;
        uint64_t preview_texture=0,error_texture=0;
        double rmse=0.,nrmse=0.,signed_bias=0.,noise=0.,p95=0.,p99=0.;
        bool report_valid=false;
        int cached_error_kind=0,cached_component=0,report_component=0;
        bool report_matched=true;
        uint32_t report_spp=0;

        void release(){
            if(!ready)return;
            init::STREAM<<lcompute::synchronize();
            if(preview_texture)init::WINDOW->unregister_texture(preview_texture);
            if(error_texture)init::WINDOW->unregister_texture(error_texture);
            preview_texture=error_texture=0;
            trace=ReferenceShader{};show_reference=decltype(show_reference){};compare=ErrorShader{};matched_shader=MatchedShader{};
            direct_shader=DrawShader{};indirect_shader=DrawShader{};geometry_shader=GeometryShader{};
            preview=lcompute::Image<float>{};gst_direct=lcompute::Image<float>{};
            gst_indirect=lcompute::Image<float>{};error=lcompute::Image<float>{};
            mean_direct=lcompute::Buffer<luisa::float4>{};mean_indirect=lcompute::Buffer<luisa::float4>{};
            m2=lcompute::Buffer<luisa::float4>{};metrics=lcompute::Buffer<luisa::float4>{};raw_comparison=lcompute::Buffer<luisa::float4>{};
            pixel_snapshot.clear();snapshot_spp=0;
            ready=diff_ready=valid=gst_valid=report_valid=matched_ready=nanite_ready=geometry_ready=false;spp=diff_spp=0;
        }

        // Match the source raster pixel center exactly, including its aspect.
        static lcompute::Float3 ray_for(lcompute::UInt2 xy,lcompute::UInt2 size,
            uint32_t sw,uint32_t sh,lcompute::Float4 fwd,lcompute::Float4 right,lcompute::Float4 up){
            using namespace lcompute;
            Float2 output=lcompute::make_float2(cast<float>(size.x),cast<float>(size.y));
            Float2 source=lcompute::make_float2(float(sw),float(sh));
            Float scale=min(output.x/source.x,output.y/source.y);
            Float2 pixel=(lcompute::make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f
                -(output-source*scale)*.5f)/scale;
            Float sx=2.f*(floor(clamp(pixel.x,0.f,source.x-1.f))+.5f)/source.x-1.f;
            Float sy=1.f-2.f*(floor(clamp(pixel.y,0.f,source.y-1.f))+.5f)/source.y;
            return normalize(fwd.xyz()+right.xyz()*(sx*right.w)+up.xyz()*(sy*up.w));
        }
        void ensure(){
            const auto vis=nanite_get_buffers(init::NANITE->renderer);
            const uint32_t widths[]={320u,640u,1280u,uint32_t(vis.width)};
            uint32_t w=std::min(widths[std::clamp(reference_resolution,0,3)],uint32_t(vis.width));
            uint32_t h=w==vis.width?uint32_t(vis.height):std::max(1u,uint32_t(std::lround(double(w)*vis.height/vis.width)));
            if(ready&&extent.x==w&&extent.y==h&&source_width==vis.width&&source_height==vis.height)return;
            release();extent=luisa::make_uint2(w,h);source_width=vis.width;source_height=vis.height;
            size_t count=size_t(w)*h;
            mean_direct=init::GPU.create_buffer<luisa::float4>(count);
            mean_indirect=init::GPU.create_buffer<luisa::float4>(count);
            m2=init::GPU.create_buffer<luisa::float4>(count);
            preview=init::GPU.create_image<float>(lcompute::PixelStorage::BYTE4,w,h);
            preview_texture=init::WINDOW->register_texture(preview,lcompute::Sampler::linear_point_edge());
            auto &gi=*GI;
            trace=init::GPU.compile<2>([&,vis](lcompute::ImageFloat image,
                lcompute::Float4 eye,lcompute::Float4 fwd,lcompute::Float4 right,lcompute::Float4 up,
                lcompute::Float4 sun,lcompute::UInt2 size,lcompute::UInt first,lcompute::UInt bounces,lcompute::UInt mode){
                using namespace lcompute;
                UInt2 xy=dispatch_id().xy();UInt index=xy.y*size.x+xy.x;
                Float3 ray=ray_for(xy,size,vis.width,vis.height,fwd,right,up);
                UInt seed=gst::Gpu::random_bits(index^gst::Gpu::random_bits(first+1u));
                auto r=gi.reference_components(eye.xyz(),ray,sun.xyz(),seed,bounces,first==0u);
                Float3 d=r.direct,i=r.indirect;
                Float3 variance=lcompute::make_float3(0.f);
                if_(first>0u,[&]{
                    Float3 pd=mean_direct->read(index).xyz(),pi=mean_indirect->read(index).xyz();
                    d=pd; // direct component is evaluated exactly once per capture
                    Float3 dd=lcompute::make_float3(0.f),di=i-pi;
                    d=pd+dd/cast<float>(first+1u);i=pi+di/cast<float>(first+1u);
                    variance=m2->read(index).xyz()+lcompute::make_float3(
                        dot(di,r.indirect-i),
                        0.f,dot(di,r.indirect-i))/3.f;
                });
                mean_direct->write(index,lcompute::make_float4(d,1.f));
                mean_indirect->write(index,lcompute::make_float4(i,1.f));
                m2->write(index,lcompute::make_float4(variance,0.f));
                Float3 display=d+i;
                if_(mode==1u,[&]{display=d;});
                if_(mode==2u,[&]{display=i;});
                if_(mode==3u,[&]{
                    Float se=sqrt(max(0.f,variance.x)/max(1.f,cast<float>(first)*cast<float>(first+1u)));
                    display=lcompute::make_float3(se*10.f);
                });
                display=max(display,lcompute::make_float3(0.f));
                display=pow(display/(1.f+display),lcompute::make_float3(1.f/2.2f));
                image.write(xy,lcompute::make_float4(display,1.f));
            });
            show_reference=init::GPU.compile<2>([&](lcompute::ImageFloat image,
                lcompute::UInt2 size,lcompute::UInt samples,lcompute::UInt mode){
                using namespace lcompute;
                UInt2 xy=dispatch_id().xy();UInt index=xy.y*size.x+xy.x;
                Float3 d=mean_direct->read(index).xyz(),i=mean_indirect->read(index).xyz();
                Float3 display=d+i;
                if_(mode==1u,[&]{display=d;});
                if_(mode==2u,[&]{display=i;});
                if_(mode==3u,[&]{
                    Float variance=m2->read(index).x;
                    Float se=sqrt(max(0.f,variance)/max(1.f,cast<float>(samples)*cast<float>(samples-1u)));
                    display=lcompute::make_float3(se*10.f);
                });
                display=max(display,lcompute::make_float3(0.f));
                display=pow(display/(1.f+display),lcompute::make_float3(1.f/2.2f));
                image.write(xy,lcompute::make_float4(display,1.f));
            });
            ready=true;valid=false;
        }

        void advance(const nanite_camera &camera){
            ensure();
            const auto vis=nanite_get_buffers(init::NANITE->renderer);
            std::array<float,20> now{
                camera.position[0],camera.position[1],camera.position[2],
                camera.forward[0],camera.forward[1],camera.forward[2],
                camera.right[0],camera.right[1],camera.right[2],
                camera.up[0],camera.up[1],camera.up[2],camera.tan_half_fov_y,0.f,
                sun_color[0]*sun_intensity,sun_color[1]*sun_intensity,sun_color[2]*sun_intensity,
                float(max_bounces),float(vis.width),float(vis.height)};
            if(!valid||now!=key){spp=diff_spp=0;key=now;captured_view=camera;valid=true;gst_valid=report_valid=false;}
            auto eye=luisa::make_float4(camera.position[0],camera.position[1],camera.position[2],0.f);
            auto forward=luisa::make_float4(camera.forward[0],camera.forward[1],camera.forward[2],0.f);
            auto right=luisa::make_float4(camera.right[0],camera.right[1],camera.right[2],
                camera.tan_half_fov_y*float(vis.width)/float(vis.height));
            auto up=luisa::make_float4(camera.up[0],camera.up[1],camera.up[2],camera.tan_half_fov_y);
            auto sun=luisa::make_float4(now[14],now[15],now[16],0.f);
            for(int j=0;j<spp_step&&spp<65536u;++j){
                init::STREAM<<trace(preview,eye,forward,right,up,sun,extent,spp,uint32_t(max_bounces),uint32_t(display_mode)).dispatch(extent);
                ++spp;
            }
        }

        void difference(const nanite_camera &view){
            if(!diff_ready){
                gst_direct=init::GPU.create_image<float>(lcompute::PixelStorage::FLOAT4,extent.x,extent.y);
                gst_indirect=init::GPU.create_image<float>(lcompute::PixelStorage::FLOAT4,extent.x,extent.y);
                error=init::GPU.create_image<float>(lcompute::PixelStorage::BYTE4,extent.x,extent.y);
                metrics=init::GPU.create_buffer<luisa::float4>(size_t(extent.x)*extent.y);
                raw_comparison=init::GPU.create_buffer<luisa::float4>(size_t(extent.x)*extent.y*4u);
                error_texture=init::WINDOW->register_texture(error,lcompute::Sampler::linear_point_edge());
                compare=init::GPU.compile<2>([&](lcompute::ImageFloat out,lcompute::ImageFloat gd,lcompute::ImageFloat gi,
                    lcompute::UInt2 size,lcompute::Float gain,lcompute::UInt component,lcompute::UInt kind,lcompute::UInt samples){
                    using namespace lcompute;
                    UInt2 xy=dispatch_id().xy();UInt index=xy.y*size.x+xy.x;
                    Float3 ad=gd.read(xy).xyz(),ai=gi.read(xy).xyz();
                    Float3 bd=mean_direct->read(index).xyz(),bi=mean_indirect->read(index).xyz();
                    Float3 a=ad+ai,b=bd+bi;
                    // Store every component in linear HDR, independently of
                    // the selected display metric or tone mapping.
                    raw_comparison->write(index*4u,lcompute::make_float4(ad,1.f));
                    raw_comparison->write(index*4u+1u,lcompute::make_float4(ai,1.f));
                    raw_comparison->write(index*4u+2u,lcompute::make_float4(bd,1.f));
                    raw_comparison->write(index*4u+3u,lcompute::make_float4(bi,1.f));
                    Float variance=m2->read(index).x;
                    if_(component==1u,[&]{a=gd.read(xy).xyz();b=mean_direct->read(index).xyz();variance=m2->read(index).y;});
                    if_(component==2u,[&]{a=gi.read(xy).xyz();b=mean_indirect->read(index).xyz();variance=m2->read(index).z;});
                    Float3 delta=a-b;
                    Float mse=dot(delta,delta)/3.f,ref2=dot(b,b)/3.f;
                    Float bias=dot(delta,lcompute::make_float3(.2126f,.7152f,.0722f));
                    Float se2=max(0.f,variance)/max(1.f,cast<float>(samples)*cast<float>(samples-1u));
                    metrics->write(index,lcompute::make_float4(mse,ref2,bias,se2));
                    // Relative max-channel error is symmetric, with no
                    // arbitrary .005 radiance floor hiding dark surfaces.
                    // Identical black channels are exactly zero.
                    auto relative=[&](Float3 x,Float3 y){
                        Float3 r=abs(x-y)/max(max(abs(x),abs(y)),lcompute::make_float3(1.e-12f));
                        return max(r.x,max(r.y,r.z));
                    };
                    auto tonemap=[](Float3 c){
                        c=max(c,lcompute::make_float3(0.f));
                        return pow(c/(1.f+c),lcompute::make_float3(1.f/2.2f));
                    };
                    // Logarithmic display: at gain 1, 0.1%, 1%, 10% and
                    // 100% relative errors occupy distinct visible levels.
                    auto contrast=[&](Float x){return clamp(log(1.f+1000.f*max(0.f,x)*gain)/6.90875478f,0.f,1.f);};
                    auto palette=[](Float t){
                        // Black -> blue -> cyan -> yellow -> white.
                        return lcompute::make_float3(clamp(t*4.f-2.f,0.f,1.f),
                            clamp(t*4.f-1.f,0.f,1.f),
                            clamp(t*4.f,0.f,1.f)-clamp(t*4.f-2.f,0.f,1.f)+clamp(t*4.f-3.f,0.f,1.f));
                    };
                    Float e=clamp(sqrt(mse)*gain,0.f,1.f);
                    Float3 heat=palette(e);
                    if_(kind==1u,[&]{heat=palette(contrast(relative(a,b)));});
                    if_(kind==2u,[&]{
                        Float s=clamp(abs(bias)*gain,0.f,1.f);
                        heat=lcompute::make_float3(0.f,0.f,s);
                        if_(bias>0.f,[&]{heat=lcompute::make_float3(s,0.f,0.f);});
                    });
                    if_(kind==3u,[&]{heat=lcompute::make_float3(clamp(sqrt(se2)*gain,0.f,1.f));});
                    if_(kind==5u,[&]{Float3 c=max(a,lcompute::make_float3(0.f));heat=pow(c/(1.f+c),lcompute::make_float3(1.f/2.2f));});
                    if_(kind==6u,[&]{heat=tonemap(b);});
                    // Display-domain differences expose precisely the
                    // brightness/colour differences visible in the previews.
                    if_(kind==7u,[&]{Float3 d=abs(tonemap(a)-tonemap(b));heat=palette(contrast(max(d.x,max(d.y,d.z))));});
                    if_(kind==8u,[&]{
                        Float magnitude=contrast(relative(a,b));
                        heat=lcompute::make_float3(magnitude,0.f,magnitude);
                        if_(bias>0.f,[&]{heat=lcompute::make_float3(magnitude,0.f,0.f);});
                        if_(bias<0.f,[&]{heat=lcompute::make_float3(0.f,0.f,magnitude);});
                    });
                    // Never let direct and indirect errors cancel each
                    // other in the combined image.
                    if_(kind==9u,[&]{heat=palette(contrast(max(relative(ad,bd),max(relative(ai,bi),relative(ad+ai,bd+bi)))));});
                    if_(kind==10u,[&]{
                        heat=lcompute::make_float3(0.f);
                        if_((ad.x!=bd.x)|(ad.y!=bd.y)|(ad.z!=bd.z)|(ai.x!=bi.x)|(ai.y!=bi.y)|(ai.z!=bi.z),[&]{heat=lcompute::make_float3(1.f);});
                    });
                    if_(kind==11u,[&]{
                        heat=palette(contrast(sqrt(mse)/max(1.e-12f,sqrt(se2))*.01f));
                        if_(samples<2u,[&]{heat=lcompute::make_float3(.5f);});
                    });
                    out.write(xy,lcompute::make_float4(heat,1.f));
                });
                diff_ready=true;
            }
            if(!gst_valid||cached_matched!=matched||cached_exact_direct!=exact_direct||cached_final_gather!=final_gather||(!matched&&cached_lod!=init::NANITE->config.lod_pixels)){
                if(matched){
                    const auto vis=nanite_get_buffers(init::NANITE->renderer);
                    if(!matched_ready){
                        auto &gi=*GI;
                        const bool gather=final_gather;
                        matched_shader=init::GPU.compile<2>([&,vis,gather](lcompute::ImageFloat gd,lcompute::ImageFloat giout,
                            lcompute::Float4 eye,lcompute::Float4 fwd,lcompute::Float4 right,lcompute::Float4 up,
                            lcompute::Float4 sun,lcompute::UInt2 size,lcompute::UInt use_exact){
                            using namespace lcompute;
                            UInt2 xy=dispatch_id().xy();
                            auto ray=ray_for(xy,size,vis.width,vis.height,fwd,right,up);
                            auto h=gi.primary(eye.xyz(),ray);
                            Float3 d=lcompute::make_float3(0.f),i=lcompute::make_float3(0.f);
                            if_(h.hit,[&]{
                                if_(use_exact!=0u,[&]{d=gi.direct(h.position,h.normal,h.normal,h.domain,sun.xyz(),false);})
                                .else_([&]{d=gi.direct(h.position,h.normal,h.normal,h.domain,sun.xyz(),true);});
                                d+=gi.material_emission(h.domain);
                                if(gather)i=gi.gather_indirect(h.position,h.normal,h.domain,sun.xyz());
                                else i=gi.sample_realtime(h.position,h.normal,h.domain,sun.xyz()).indirect;
                            });
                            gd.write(xy,lcompute::make_float4(d,1.f));giout.write(xy,lcompute::make_float4(i,1.f));
                        });
                        matched_ready=true;
                    }
                    auto eye=luisa::make_float4(view.position[0],view.position[1],view.position[2],0.f);
                    auto fwd=luisa::make_float4(view.forward[0],view.forward[1],view.forward[2],0.f);
                    auto right=luisa::make_float4(view.right[0],view.right[1],view.right[2],
                        view.tan_half_fov_y*float(vis.width)/float(vis.height));
                    auto up=luisa::make_float4(view.up[0],view.up[1],view.up[2],view.tan_half_fov_y);
                    auto sun=luisa::make_float4(key[14],key[15],key[16],0.f);
                    init::STREAM<<matched_shader(gst_direct,gst_indirect,eye,fwd,right,up,sun,extent,uint32_t(exact_direct)).dispatch(extent);
                }else{
                    if(!nanite_ready){direct_shader=compile_view(14u);indirect_shader=compile_view(15u);nanite_ready=true;}
                    draw(direct_shader,gst_direct,view);draw(indirect_shader,gst_indirect,view);
                }
                cached_matched=matched;cached_exact_direct=exact_direct;cached_final_gather=final_gather;cached_lod=init::NANITE->config.lod_pixels;gst_valid=true;
            }
            if(error_kind==4){
                // Original primary depth vs current Nanite visibility. No
                // radiance is involved, so white outlines here identify
                // geometry discrepancies rather than GI errors.
                const auto vis=nanite_get_buffers(init::NANITE->renderer);
                if(!geometry_ready){
                    auto &ids=*static_cast<lcompute::Buffer<uint32_t>*>(vis.id);
                    auto &depth=*static_cast<lcompute::Buffer<uint32_t>*>(vis.depth);
                    auto &gi=*GI;
                    geometry_shader=init::GPU.compile<2>([&,vis](lcompute::ImageFloat out,
                        lcompute::Float4 eye,lcompute::Float4 fwd,lcompute::Float4 right,lcompute::Float4 up,
                        lcompute::UInt2 size){
                        using namespace lcompute;
                        UInt2 xy=dispatch_id().xy();
                        Float2 src=lcompute::make_float2(float(vis.width),float(vis.height));
                        Float2 dst=lcompute::make_float2(cast<float>(size.x),cast<float>(size.y));
                        Float scale=min(dst.x/src.x,dst.y/src.y);
                        Float2 pixel=(lcompute::make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f-(dst-src*scale)*.5f)/scale;
                        UInt ix=cast<uint32_t>(clamp(floor(pixel.x),0.f,src.x-1.f));
                        UInt iy=cast<uint32_t>(clamp(floor(pixel.y),0.f,src.y-1.f));
                        UInt index=iy*vis.width+ix;
                        auto ray=ray_for(xy,size,vis.width,vis.height,fwd,right,up);
                        auto h=gi.primary(eye.xyz(),ray);
                        Bool raster_hit=ids->read(index)!=NANITE_INVALID_ID;
                        Float3 color=lcompute::make_float3(0.f);
                        if_(raster_hit!=h.hit,[&]{color=lcompute::make_float3(1.f);});
                        if_(raster_hit&h.hit,[&]{
                            Float z=h.distance*dot(ray,fwd.xyz());
                            Float raster=as<float>(depth->read(index));
                            Float delta=abs(z-raster)/max(abs(z),1.e-5f);
                            color=lcompute::make_float3(clamp(delta*100.f,0.f,1.f));
                        });
                        out.write(xy,lcompute::make_float4(color,1.f));
                    });
                    geometry_ready=true;
                }
                auto eye=luisa::make_float4(view.position[0],view.position[1],view.position[2],0.f);
                auto fwd=luisa::make_float4(view.forward[0],view.forward[1],view.forward[2],0.f);
                auto right=luisa::make_float4(view.right[0],view.right[1],view.right[2],
                    view.tan_half_fov_y*float(vis.width)/float(vis.height));
                auto up=luisa::make_float4(view.up[0],view.up[1],view.up[2],view.tan_half_fov_y);
                init::STREAM<<geometry_shader(error,eye,fwd,right,up,extent).dispatch(extent);
            }else init::STREAM<<compare(error,gst_direct,gst_indirect,extent,gain,uint32_t(error_component),uint32_t(error_kind),spp).dispatch(extent);
            diff_spp=spp;cached_error_kind=error_kind;cached_component=error_component;cached_gain=gain;
            snapshot_spp=0;report_valid=false;
        }

        void measure(){
            if(!diff_ready||!diff_spp||cached_error_kind==4)return;
            std::vector<luisa::float4> values(size_t(extent.x)*extent.y);
            init::STREAM<<metrics.copy_to(values.data())<<lcompute::synchronize();
            pixel_snapshot.resize(values.size()*4u);
            init::STREAM<<raw_comparison.copy_to(pixel_snapshot.data())<<lcompute::synchronize();
            snapshot_spp=diff_spp;
            double e=0.,r=0.,b=0.,v=0.,relative_sum=0.;
            size_t changed=0;
            std::vector<float> errors,relatives;errors.reserve(values.size());relatives.reserve(values.size());
            for(size_t i=0;i<values.size();++i){
                auto x=values[i];
                if(!std::isfinite(x.x)||!std::isfinite(x.y)||!std::isfinite(x.z)||!std::isfinite(x.w))continue;
                e+=x.x;r+=x.y;b+=x.z;v+=x.w;errors.push_back(std::sqrt(std::max(0.f,x.x)));
                auto ad=pixel_snapshot[i*4u],ai=pixel_snapshot[i*4u+1u];
                auto bd=pixel_snapshot[i*4u+2u],bi=pixel_snapshot[i*4u+3u];
                double rel=0.;bool diff=false;
                for(uint32_t c=0;c<3u;++c){
                    double a=cached_component==1?ad[c]:cached_component==2?ai[c]:double(ad[c])+ai[c];
                    double z=cached_component==1?bd[c]:cached_component==2?bi[c]:double(bd[c])+bi[c];
                    rel=std::max(rel,std::abs(a-z)/std::max({std::abs(a),std::abs(z),1.e-12}));
                    diff|=ad[c]!=bd[c]||ai[c]!=bi[c];
                }
                relative_sum+=rel;relatives.push_back(float(rel));changed+=diff;
            }
            if(errors.empty())return;
            double n=double(errors.size());
            rmse=std::sqrt(e/n);nrmse=std::sqrt(e/std::max(r,1.e-20));
            signed_bias=b/n;noise=std::sqrt(v/n);
            std::sort(errors.begin(),errors.end());
            p95=errors[size_t(.95*(errors.size()-1u))];p99=errors[size_t(.99*(errors.size()-1u))];max_error=errors.back();
            std::sort(relatives.begin(),relatives.end());relative_mean=relative_sum/n;
            relative_p95=relatives[size_t(.95*(relatives.size()-1u))];changed_percent=100.*double(changed)/n;
            report_valid=true;report_spp=diff_spp;report_component=cached_component;report_matched=cached_matched;
            std::fprintf(stderr,"GST comparison: %u SPP, RMSE %.8g, NRMSE %.5f%%, signed luminance %.8g, PT standard error %.8g, p95 %.8g, p99 %.8g\n",
                report_spp,rmse,nrmse*100.,signed_bias,noise,p95,p99);
        }

        void export_comparison(){
            if(!diff_ready||!diff_spp||cached_error_kind==4)return;
            if(snapshot_spp!=diff_spp)measure();
            if(pixel_snapshot.size()!=size_t(extent.x)*extent.y*4u)return;
            const char *filename=std::getenv("GST_COMPARISON_CSV");
            if(!filename||!*filename)filename="gst-comparison.csv";
            std::ofstream out(filename);
            if(!out){std::fprintf(stderr,"GST: could not open %s\n",filename);return;}
            out<<"x,y,spp,bounces,matched,exact_direct,final_gather,channel,gst_direct,gst_indirect,pt_direct,pt_indirect,delta_direct,delta_indirect,delta_combined\n";
            out<<std::setprecision(std::numeric_limits<double>::max_digits10);
            for(uint32_t y=0;y<extent.y;++y)for(uint32_t x=0;x<extent.x;++x){
                size_t i=(size_t(y)*extent.x+x)*4u;
                for(uint32_t c=0;c<3u;++c){
                    double a=pixel_snapshot[i][c],b=pixel_snapshot[i+1u][c],d=pixel_snapshot[i+2u][c],e=pixel_snapshot[i+3u][c];
                    out<<x<<','<<y<<','<<diff_spp<<','<<max_bounces<<','<<cached_matched<<','<<cached_exact_direct<<','<<cached_final_gather<<','<<c<<','
                       <<a<<','<<b<<','<<d<<','<<e<<','<<a-d<<','<<b-e<<','<<(a+b)-(d+e)<<'\n';
                }
            }
            if(out)std::fprintf(stderr,"GST: exported linear HDR comparison to %s\n",filename);
        }

        void show(uint64_t texture){
            auto available=ImGui::GetContentRegionAvail();
            if(available.x<=1.f||available.y<=1.f)return;
            float ratio=float(extent.x)/float(extent.y);
            float width=std::min(available.x,available.y*ratio);
            if(width>1.f){
                ImGui::Image(static_cast<ImTextureID>(texture),ImVec2(width,width/ratio));
                if(texture==error_texture&&inspect_pixels&&snapshot_spp==diff_spp&&cached_error_kind!=4&&
                   pixel_snapshot.size()==size_t(extent.x)*extent.y*4u&&ImGui::IsItemHovered()){
                    auto p=ImGui::GetMousePos(),lo=ImGui::GetItemRectMin();
                    uint32_t x=std::min(extent.x-1u,uint32_t(std::max(0.f,(p.x-lo.x)/width)*extent.x));
                    uint32_t y=std::min(extent.y-1u,uint32_t(std::max(0.f,(p.y-lo.y)/(width/ratio))*extent.y));
                    size_t i=(size_t(y)*extent.x+x)*4u;
                    ImGui::BeginTooltip();
                    ImGui::Text("Pixel %u,%u | %u SPP | linear HDR",x,y,snapshot_spp);
                    for(uint32_t c=0;c<3u;++c){
                        double a=pixel_snapshot[i][c],b=pixel_snapshot[i+1u][c],d=pixel_snapshot[i+2u][c],e=pixel_snapshot[i+3u][c];
                        ImGui::Text("%c direct GST %.9g PT %.9g delta %+.9g","RGB"[c],a,d,a-d);
                        ImGui::Text("  indirect GST %.9g PT %.9g delta %+.9g",b,e,b-e);
                        ImGui::Text("  combined delta %+.9g",(a+b)-(d+e));
                    }
                    ImGui::EndTooltip();
                }
            }
        }

        void windows(const nanite_camera &view){
            if(!bounce_mode_initialized){
                if(const char *v=std::getenv("GST_FIRST_BOUNCE_ONLY");v&&v[0]=='1')max_bounces=2;
                bounce_mode_initialized=true;
            }
            if(!ImGui::GetIO().WantTextInput &&
                (ImGui::IsKeyPressed(ImGuiKey_Enter,false)||ImGui::IsKeyPressed(ImGuiKey_KeypadEnter,false))){
                if(GI->exact_visibility())running=!running;
            }
            bool advanced=false;
            auto advance_once=[&]{if(running&&!advanced){advance(view);advanced=true;}};
            ImGui::SetNextWindowCollapsed(true,ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowBgAlpha(.25f);
            if(ImGui::Begin("Path traced reference")){
                if(!GI->exact_visibility())ImGui::TextWrapped("Unavailable: original model visibility exceeds its budget.");
                else {
                    ImGui::TextUnformatted(running?"Tracing | Enter to pause":"Paused | Enter to trace");
                    if(ImGui::SliderInt("Bounces",&max_bounces,1,32)){valid=false;gst_valid=report_valid=false;spp=diff_spp=0;}
                    ImGui::SliderInt("SPP / frame",&spp_step,1,4);
                    if(ImGui::Combo("Reference resolution",&reference_resolution,"320 wide\0" "640 wide\0" "1280 wide\0" "Native raster resolution\0")){release();valid=false;}
                    if(ImGui::Combo("Reference component",&display_mode,"Combined\0Direct + emission\0Indirect\0Standard error (10x)\0")&&ready&&spp)
                        init::STREAM<<show_reference(preview,extent,spp,uint32_t(display_mode)).dispatch(extent);
                    if(ImGui::Button("Reset accumulation")){valid=false;gst_valid=report_valid=false;spp=diff_spp=0;}
                    auto available=ImGui::GetContentRegionAvail();
                    if(available.x>1.f&&available.y>24.f){
                        advance_once();
                        if(ready&&spp>0u){
                            ImGui::Text("%u SPP | %u x %u | diffuse / no sky",spp,extent.x,extent.y);
                            show(preview_texture);
                        }else ImGui::TextUnformatted("No reference captured yet.");
                    }
                }
            }
            ImGui::End();
            ImGui::SetNextWindowCollapsed(true,ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowBgAlpha(.25f);
            if(ImGui::Begin("GST vs path tracing")){
                if(!GI->exact_visibility())ImGui::TextWrapped("Unavailable: reference requires original model visibility.");
                else {
                    ImGui::TextUnformatted(running?"Tracing | Enter to pause":"Paused | Enter to trace");
                    ImGui::Checkbox("Match original primary geometry",&matched);
                    if(matched){
                        ImGui::Checkbox("Exact BVH direct (validation)",&exact_direct);
                        if(ImGui::Checkbox("128-ray final gather (validation)",&final_gather)){matched_ready=false;gst_valid=false;}
                    }
                    ImGui::Combo("Component",&error_component,"Combined\0Direct + emission\0Indirect\0");
                    ImGui::Combo("Error metric",&error_kind,"Absolute HDR RMS\0Relative RGB (log)\0Signed absolute luminance\0PT standard error\0Geometry depth mismatch\0GST component (HDR preview)\0Reference component (HDR preview)\0Display-space difference (log)\0Signed relative RGB (log)\0All components relative (log)\0Any unequal RGB (binary)\0Error / PT standard error\0");
                    ImGui::SliderFloat("Error gain",&gain,.01f,100.f,"%.3f",ImGuiSliderFlags_Logarithmic);
                    if(error_kind==1||error_kind==9)
                        ImGui::TextWrapped("Log relative scale, gain 1: black 0; dark blue 0.1%%; blue/cyan 1%%; yellow 10-50%%; white 100%%.");
                    if(error_kind==7)ImGui::TextWrapped("Log absolute difference after identical tone mapping. Gain 1: white = full display-range difference.");
                    if(error_kind==8)ImGui::TextWrapped("Red: GST brighter; blue: darker; magenta: equal luminance but different RGB.");
                    if(error_kind==9)ImGui::TextWrapped("Maximum error across direct, indirect and combined; independent of Component. Geometry has its own mode.");
                    if(error_kind==10)ImGui::TextWrapped("White = any unequal direct/indirect RGB, including reference sampling noise.");
                    if(error_kind==11)ImGui::TextWrapped("Relative to estimated PT standard error; grey when fewer than two samples.");
                    ImGui::Checkbox("Inspect exact pixel values (paused)",&inspect_pixels);
                    const bool settings_changed=!gst_valid||cached_matched!=matched||
                        cached_exact_direct!=exact_direct||cached_final_gather!=final_gather||cached_error_kind!=error_kind||
                        cached_component!=error_component||cached_gain!=gain||diff_spp!=spp;
                    // Matched comparisons use the frozen camera, even if the
                    // live camera has moved. Raster comparisons cannot reuse
                    // another camera's visibility buffer.
                    const bool can_refresh=matched&&error_kind!=4;
                    if(!running&&ready&&valid&&spp&&settings_changed&&can_refresh){
                        report_valid=false;difference(captured_view);
                    }
                    if(!running&&settings_changed&&!can_refresh)
                        ImGui::TextWrapped("Resume tracing to refresh the live Nanite comparison.");
                    if(running){advance_once();if(ready&&spp>0u)difference(view);}
                    if(ImGui::Button("Measure cached comparison"))measure();
                    ImGui::SameLine();
                    if(ImGui::Button("Export HDR CSV"))export_comparison();
                    if(!running&&inspect_pixels&&diff_spp&&snapshot_spp!=diff_spp&&cached_error_kind!=4)measure();
                    if(report_valid){
                        ImGui::Text("%s / %s at %u SPP: RMSE %.5g | NRMSE %.3f%%",
                            report_matched?"matched":"Nanite",report_component==1?"direct":report_component==2?"indirect":"combined",
                            report_spp,rmse,nrmse*100.);
                        ImGui::Text("Signed %.5g | PT SE %.5g | p95 %.5g | p99 %.5g",signed_bias,noise,p95,p99);
                        ImGui::Text("Noise-adjusted RMSE estimate %.5g",std::sqrt(std::max(0.,rmse*rmse-noise*noise)));
                        ImGui::Text("Max HDR RMS %.6g | mean relative %.3f%% | p95 relative %.3f%%",max_error,relative_mean*100.,relative_p95*100.);
                        ImGui::Text("Unequal direct/indirect pixels %.3f%%",changed_percent);
                    }
                    auto available=ImGui::GetContentRegionAvail();
                    if(available.x>1.f&&available.y>24.f){
                        if(diff_ready&&diff_spp>0u){
                            ImGui::Text("%u reference SPP | cached %s",diff_spp,
                                cached_error_kind==4?"geometry mismatch":(cached_error_kind==9||cached_error_kind==10)?"all lighting components":cached_component==1?"direct":cached_component==2?"indirect":"combined");
                            show(error_texture);
                        }else ImGui::TextUnformatted("Capture a path-traced reference first.");
                    }
                }
            }
            ImGui::End();
        }
    };
    static ReferenceViews REFERENCE;

    using DiagnosticShader=lcompute::Shader2D<lcompute::Image<float>,lcompute::Image<float>,uint32_t>;
    struct SharedDiagnostics {
        bool ready=false,drawn=false;
        lcompute::Image<float> field;
        DrawShader produce;
        DiagnosticShader visualize;
        void begin(){drawn=false;}
        void ensure(const nanite_camera &view){
            if(!ready){
                const auto vis=nanite_get_buffers(init::NANITE->renderer);
                uint32_t w=std::min(640u,uint32_t(vis.width));
                uint32_t h=std::max(1u,uint32_t(std::lround(double(w)*vis.height/vis.width)));
                field=init::GPU.create_image<float>(lcompute::PixelStorage::FLOAT4,w,h);
                produce=compile_view(16u);
                visualize=init::GPU.compile<2>([](lcompute::ImageFloat out,lcompute::ImageFloat field,lcompute::UInt mode){
                    using namespace lcompute;
                    UInt2 xy=dispatch_id().xy();Float4 packed=field.read(xy);
                    UInt flags=cast<uint32_t>(packed.w);
                    Float3 color=lcompute::make_float3(0.f);
                    if_((flags&1u)!=0u,[&]{
                        if_(mode==2u,[&]{
                            Float3 L=max(packed.xyz(),lcompute::make_float3(0.f));
                            color=pow(L/(1.f+L),lcompute::make_float3(1.f/2.2f));
                        }).else_([&]{
                            color=lcompute::make_float3(.8f,.04f,.6f);
                            if_((flags&2u)!=0u,[&]{
                                color=lcompute::make_float3(.08f,.75f,.2f);
                                if_((mode==10u)&((flags&16u)==0u),[&]{color=lcompute::make_float3(1.f,.04f,.02f);});
                                if_((mode==11u)&((flags&8u)!=0u),[&]{color=lcompute::make_float3(.04f,.7f,1.f);});
                                if_((flags&4u)!=0u,[&]{color=lcompute::make_float3(1.f,.55f,.04f);});
                            });
                        });
                    });
                    out.write(xy,lcompute::make_float4(color,1.f));
                });
                ready=true;
            }
            if(!drawn){draw(produce,field,view);drawn=true;}
        }
        void release(){
            if(!ready)return;
            produce=DrawShader{};visualize=DiagnosticShader{};
            field=lcompute::Image<float>{};ready=drawn=false;
        }
    };
    static SharedDiagnostics DIAGNOSTICS;

    static void imgui(const nanite_camera &view)
    {
        ImGui::PushStyleColor(ImGuiCol_TitleBgCollapsed, ImVec4(.07f,.07f,.07f,.32f));
        DIAGNOSTICS.begin();
        for (auto &shader : init::SHADERS)
        {
            ImGui::SetNextWindowCollapsed(true, ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowBgAlpha(.25f);
            if (ImGui::Begin(shader.name))
            {
                auto available = ImGui::GetContentRegionAvail();
                if (available.x > 1.f && available.y > 1.f)
                {
                    const bool shared=shader.mode==2u||shader.mode==5u||shader.mode==10u||shader.mode==11u;
                    if(shared)DIAGNOSTICS.ensure(view);
                    if (!shader.ready)
                    {
                        const auto vis = nanite_get_buffers(init::NANITE->renderer);
                        uint32_t width=std::min(shader.mode==12u?320u:640u,uint32_t(vis.width));
                        uint32_t height=std::max(1u,uint32_t(std::lround(double(width)*vis.height/vis.width)));
                        if(shared){width=DIAGNOSTICS.field.size().x;height=DIAGNOSTICS.field.size().y;}
                        shader.viewport_image = init::GPU.create_image<float>(
                            lcompute::PixelStorage::BYTE4,width,height);
                        if(!shared)shader.viewport_shader = compile_view(shader.mode);
                        shader.viewport_texture = init::WINDOW->register_texture(
                            shader.viewport_image,lcompute::Sampler::linear_point_edge());
                        shader.ready = true;
                    }
                    if(shared)init::STREAM<<DIAGNOSTICS.visualize(shader.viewport_image,
                        DIAGNOSTICS.field,shader.mode).dispatch(shader.viewport_image.size());
                    else draw(shader.viewport_shader,shader.viewport_image,view);
                    float ratio = float(init::NANITE->config.width)/float(init::NANITE->config.height);
                    float width = std::min(available.x,available.y*ratio);
                    ImGui::Image(static_cast<ImTextureID>(shader.viewport_texture),ImVec2(width,width/ratio));
                }
            }
            ImGui::End();
        }
        REFERENCE.windows(view);
        ImGui::PopStyleColor();
        if (ImGui::Begin("debug"))
        {
            ImGui::Text("%.1f FPS",ImGui::GetIO().Framerate);
            ImGui::Text("GST: %u patches, %u links",GI->stats.patches,GI->stats.coefficients);
            ImGui::Text("GST buffers: %.2f MiB",double(GI->device_bytes())/1048576.);
            ImGui::TextUnformatted("GST: variance-aware surface transport");
            ImGui::Text("Frame shading: %s",exact_frame?"original primary + exact solar (slow)":"Nanite / P1-P0 / exact solar fallback");
            ImGui::Text("Solar beams: %llu complete / %llu overflow",
                (unsigned long long)GI->stats.solar_complete_tiles,(unsigned long long)GI->stats.solar_overflow_tiles);
            ImGui::Text("Surface charts: %llu | mass error %.3g",
                (unsigned long long)GI->stats.charts,GI->stats.mass_error);
            ImGui::Text("Basis: %u / %llu reserved nodes | scale %.3g",
                GI->stats.patches,(unsigned long long)GI->stats.basis_node_bound,GI->stats.basis_scale);
            ImGui::Text("Coarsened P1: %llu | constant charts: %llu",
                (unsigned long long)GI->stats.coarsened_charts,(unsigned long long)GI->stats.constant_charts);
            ImGui::Text("First-reflection solar rays: %llu",(unsigned long long)GI->stats.solar_quadrature_rays);
            ImGui::Text("Integrated receiver rows: %llu | deferred: %llu",
                (unsigned long long)GI->stats.integrated_seeds,(unsigned long long)GI->stats.refinement_skipped);
            ImGui::Text("Transport rays: %llu | unmapped: %llu | scaled rows: %llu",
                (unsigned long long)GI->stats.refinement_rays,(unsigned long long)GI->stats.refinement_unmapped,
                (unsigned long long)GI->stats.scaled_rows);
            ImGui::Text("Area-weighted escape %.4f | missing %.6f",GI->stats.mean_escape,GI->stats.mean_missing);
            ImGui::Text("Compressed rows %llu | tail coefficient L1 %.4f",(unsigned long long)GI->stats.compressed_rows,GI->stats.mean_compression_l1);
            ImGui::Text("Far group candidates %llu | grouped links %llu | source-weighted tail error %.5g",
                (unsigned long long)GI->stats.far_blocks,(unsigned long long)GI->stats.compressed_pairs,GI->stats.mean_compression_radiance);
            ImGui::Text("Pilot %llu | correction %llu | detail %llu hemisphere rays",
                (unsigned long long)GI->stats.pilot_rays,(unsigned long long)GI->stats.correction_rays,(unsigned long long)GI->stats.detail_rays);
            ImGui::Text("Total construction hemisphere rays %llu | solar shadow rays %llu",
                (unsigned long long)(GI->stats.refinement_rays+GI->stats.correction_rays+GI->stats.detail_rays),
                (unsigned long long)(GI->stats.solar_quadrature_rays+GI->stats.correction_solar_rays+GI->stats.detail_shadow_rays));
            ImGui::Text("Corrected nodes %llu | measured defect RMS %.5g | estimated SE %.5g",
                (unsigned long long)GI->stats.correction_nodes,GI->stats.physical_residual_rms,GI->stats.physical_residual_se);
            ImGui::Text("Applied defect RMS %.5g | gradients %s",GI->stats.correction_rms,GI->stats.gradients_active?"on":"off");
            ImGui::Text("Solar source fit: %llu nodes | SE %.5g | change RMS %.5g",
                (unsigned long long)GI->stats.source_fit_nodes[0],GI->stats.source_noise_rms[0],GI->stats.source_fit_rms[0]);
            ImGui::Text("Source split holdout RMS: raw %.5g / fit %.5g",GI->stats.source_holdout_raw_rms,GI->stats.source_holdout_fit_rms);
            ImGui::Text("Holdout nodes %llu | rejected charts %llu",(unsigned long long)GI->stats.source_holdout_nodes,
                (unsigned long long)GI->stats.source_fit_rejected_charts);
            ImGui::Text("Solar field fit: %llu nodes | change RMS %.5g",
                (unsigned long long)GI->stats.field_fit_nodes[0],GI->stats.field_fit_rms[0]);
            ImGui::Text("Local detail cells %llu / %llu candidates | coefficient RMS %.5g",
                (unsigned long long)GI->stats.detail_cells,(unsigned long long)GI->stats.detail_candidates,GI->stats.detail_rms);
            ImGui::Text("Base solar iterations: %u; algebraic residual %.3g",GI->stats.iterations[0],GI->stats.residual[0]);
            ImGui::Text("Base emission iterations: %u; algebraic residual %.3g",GI->stats.iterations[1],GI->stats.residual[1]);
            ImGui::Text("Model visibility: %s",GI->exact_visibility()?"original triangles":"UNAVAILABLE (budget)");
            ImGui::Text("Visibility geometry: %llu tris / %.2f MiB",
                (unsigned long long)GI->stats.visibility_triangles,double(GI->stats.visibility_bytes)/1048576.);
            ImGui::Text("Recovery: green low warning, cyan partial basis, orange sampling/compression warning, pink missing");
            ImGui::Text("Native supports: %u; coverage seeds: %llu",GI->stats.native_patches,
                (unsigned long long)GI->stats.coverage_seeds);
            ImGui::Text("Warning nodes: %llu / budget misses: %llu / depth limits: %llu",
                (unsigned long long)GI->stats.unresolved_seeds,
                (unsigned long long)GI->stats.seed_budget_misses,
                (unsigned long long)GI->stats.seed_subdivision_limits);
            ImGui::Text("Unmapped sun samples: %llu",(unsigned long long)GI->stats.unmapped_sun_samples);
            ImGui::Text("Coincident layer groups: %llu",(unsigned long long)GI->stats.coincident_layers);
            ImGui::Text("Max exchange row: %.6f",GI->stats.max_row);
            ImGui::Text("Unresolved columns: %llu",(unsigned long long)GI->stats.overflow_columns);
            ImGui::Text("Dropped pairs/patches: %llu / %llu",
                (unsigned long long)GI->stats.dropped_pairs,(unsigned long long)GI->stats.dropped_patches);
            if (ImGui::SliderFloat("LOD",&init::NANITE->config.lod_pixels,.5f,16.f))
                nanite_set_lod_pixels(init::NANITE->renderer,init::NANITE->config.lod_pixels);
            ImGui::SliderFloat("Sun",&sun_intensity,0.f,16.f);
            ImGui::ColorEdit3("Sun color",sun_color.data());
        }
        ImGui::End();
    }
};

namespace init
{
    static void renderer() 
    {
        renderer::SCENE = new model::Scene(model::load_scene(init::MODEL_PATH));    
        init::NANITE = new Nanite();

        init::NANITE->config = nanite_default_config();
#if NANITE_DEBUG_TIMING
        float debug_lod_pixels = 0.f;
        if (const char *lod = std::getenv("NANITE_DEBUG_LOD_PIXELS"))
        {
            char *end = nullptr;
            const float pixels = std::strtof(lod, &end);
            if (end != lod && *end == '\0' && std::isfinite(pixels) && pixels > 0.f)
                debug_lod_pixels = pixels;
        }
#endif
        model::check(nanite_get_scene_info(renderer::SCENE->get(), &renderer::SCENE_INFO));
        model::check(nanite_get_scene_info(renderer::SCENE->get(), &init::NANITE->info));

        renderer::build_transport();
        std::fprintf(stderr,"[startup] GST complete; creating Nanite renderer\n");
        init::STREAM << lcompute::synchronize();

        init::NANITE->renderer = nanite_create(
            renderer::SCENE->get(),
            &init::GPU,
            &init::STREAM,
            &init::NANITE->config
        );
        
        model::check(bool(init::NANITE->renderer));
        init::STREAM << lcompute::synchronize();
        std::fprintf(stderr,"[startup] Nanite creation complete\n");
#if NANITE_DEBUG_TIMING
        if (debug_lod_pixels > 0.f) {
            init::NANITE->config.lod_pixels = debug_lod_pixels;
            nanite_set_lod_pixels(init::NANITE->renderer, debug_lod_pixels);
        }
#endif
        renderer::SCENE->reset();
        renderer::CAMERA = new Camera(renderer::SCENE_INFO);
    }
};

int main(int, char **argv)
{
    try
    {
        luisa::log_level_warning();
#if NANITE_DEBUG_TIMING
        init::enable_gpu_timeline();
#endif
        init::luisa(argv);
        init::imgui();
        model::register_usd_plugins(argv[0]);
        init::renderer(); 

        if(const char *exact=std::getenv("GST_EXACT_FRAME"))
            renderer::exact_frame=exact[0]=='1';
        std::fprintf(stderr,"[startup] compiling %s GST background shader\n",
            renderer::exact_frame?"exact":"bounded");
        init::MAIN = renderer::compile_view(0u);
        std::fprintf(stderr,"[startup] GST background shader ready\n");
#if NANITE_DEBUG_TIMING
        init::timeline_label("GSTBackground", init::MAIN.handle());
        init::TIMING_CSV.open("build/nanite-frame-timing.csv", std::ios::out | std::ios::trunc);
        if (!init::TIMING_CSV)
            throw std::runtime_error("Could not create build/nanite-frame-timing.csv");
        init::TIMING_CSV
            << "frame,fps,lod_pixels,frame_total_cpu_ms,prepare_frame_cpu_ms,camera_cpu_ms,"
               "nanite_render_cpu_ms,nanite_chunk_cull_cpu_ms,nanite_instance_lod_cpu_ms,"
               "nanite_command_build_cpu_ms,nanite_stream_submit_cpu_ms,"
               "gst_background_submit_cpu_ms,imgui_cpu_ms,render_frame_cpu_ms,"
               "page_service_cpu_ms,visible_chunks,visible_instances,selected_clusters,"
               "initial_visible_clusters,recovered_clusters,"
               "cluster_overflow,requested_pages,indexed_reference_draws,"
               "indexed_reference_triangles\n";
#endif

        uint frame = 0;

        while (!init::WINDOW->should_close())
        {
#if NANITE_DEBUG_TIMING
            const auto frame_begin = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/begin");
#endif
            init::WINDOW->prepare_frame();
#if NANITE_DEBUG_TIMING
            const auto prepare_done = init::debug_clock::now();
#endif

            renderer::CAMERA->update();
            auto view = renderer::CAMERA->view();
#if NANITE_DEBUG_TIMING
            const auto camera_done = init::debug_clock::now();
#endif
            if(frame==0u)std::fprintf(stderr,"[startup] first Nanite visibility dispatch\n");
            model::check(nanite_render(init::NANITE->renderer, &view));
            if(frame==0u){
                init::STREAM<<lcompute::synchronize();
                std::fprintf(stderr,"[startup] first Nanite visibility complete\n");
            }
#if NANITE_DEBUG_TIMING
            const auto nanite_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/nanite");
#endif

            if(frame==0u)std::fprintf(stderr,"[startup] first GST shading dispatch\n");
            renderer::background(view);
            if(frame==0u){
                init::STREAM<<lcompute::synchronize();
                std::fprintf(stderr,"[startup] first GST shading complete\n");
            }
#if NANITE_DEBUG_TIMING
            const auto clear_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/gst_background");
#endif
            renderer::imgui(view);
#if NANITE_DEBUG_TIMING
            const auto imgui_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/imgui");
#endif

            if(frame==0u)std::fprintf(stderr,"[startup] first present\n");
            init::WINDOW->render_frame();
            if(frame==0u)std::fprintf(stderr,"[startup] first present complete\n");
#if NANITE_DEBUG_TIMING
            const auto render_frame_done = init::debug_clock::now();
            init::timeline_mark("frame=" + std::to_string(frame + 1u) + "/present");
#endif

            if (++frame % 4u == 0u)
            {
                model::check(nanite_service(init::NANITE->renderer));
#if NANITE_DEBUG_TIMING
                init::timeline_mark("frame=" + std::to_string(frame) + "/page_service");
#endif
            }
#if NANITE_DEBUG_TIMING
            const auto frame_done = init::debug_clock::now();
            nanite_debug_timings timings{};
            model::check(nanite_get_debug_timings(init::NANITE->renderer, &timings));
            init::TIMING_CSV
                << frame << ','
                << std::fixed << std::setprecision(3)
                << ImGui::GetIO().Framerate << ','
                << init::NANITE->config.lod_pixels << ','
                << init::elapsed_ms(frame_begin, frame_done) << ','
                << init::elapsed_ms(frame_begin, prepare_done) << ','
                << init::elapsed_ms(prepare_done, camera_done) << ','
                << timings.cpu_render_api_ms << ','
                << timings.cpu_chunk_cull_ms << ','
                << timings.cpu_instance_lod_ms << ','
                << timings.cpu_command_build_ms << ','
                << timings.cpu_stream_submit_ms << ','
                << init::elapsed_ms(nanite_done, clear_done) << ','
                << init::elapsed_ms(clear_done, imgui_done) << ','
                << init::elapsed_ms(imgui_done, render_frame_done) << ','
                << timings.cpu_page_service_ms << ','
                << timings.visible_chunks << ','
                << timings.visible_instances << ','
                << timings.selected_clusters << ','
                << timings.initial_visible_clusters << ','
                << timings.recovered_clusters << ','
                << timings.cluster_overflow << ','
                << timings.requested_pages << ','
                << timings.indexed_reference_draws << ','
                << timings.indexed_reference_triangles << '\n';
            if ((frame % 60u) == 0u) init::TIMING_CSV.flush();
            if ((frame % 600u) == 0u)
                (void)init::GPU.query("vk_timeline_flush");
#endif
        }
        init::STREAM << luisa::compute::synchronize();
#if NANITE_DEBUG_TIMING
        init::timeline_mark("app/shutdown");
        (void)init::GPU.query("vk_timeline_flush");
        init::TIMING_CSV.flush();
#endif

        for (auto &shader : init::SHADERS)
            shader.unregister(init::WINDOW);
        renderer::REFERENCE.release();
        renderer::DIAGNOSTICS.release();
        init::MAIN = DrawShader{};
        renderer::GI.reset();
        nanite_destroy(init::NANITE->renderer);
        delete init::NANITE;
        delete renderer::SCENE;
        delete renderer::CAMERA;

        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
