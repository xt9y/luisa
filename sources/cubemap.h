#pragma once

#include "sources/bvh.h"
#include <luisa/runtime/event.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "third-party/LuisaCompute/src/ext/stb/stb/stb_image.h"
#undef STB_IMAGE_IMPLEMENTATION
#undef STB_IMAGE_STATIC

namespace cubemap
{
    using namespace luisa::compute;
    using bvh::U;
    using bvh::F3;
    using bvh::F4;
    using bvh::I4;
    using bvh::INVALID;
    using bvh::finite;
    using bvh::upload;

    static constexpr U SIDE = 256u, SUN_SIDE = 2048u, STEP = 4u;
    static constexpr float PI = 3.14159265359f;
    static constexpr float PREVIEW_MIN_FRESNEL=.02f,PREVIEW_FULL_FRESNEL=.04f;

    typedef struct Settings
    {
        bool model_materials = true;
        float reflectivity = .009f;
        bool sun_enabled = true;
        std::array<float, 3> sun_color{1.f, 1.f, 1.f};
        float sun_strength = 2.f, sun_azimuth = 35.f, sun_elevation = 65.f;

        bool operator==(const Settings &) const = default;
    } Settings;


    typedef struct Progress {
        U faces = 0u, light_faces = 0u, total_light_faces = 0u;
        U sun_rows = 0u;
        U exact_rows = 0u, height = 0u;
        bool moving = false, refining = false;
    } Progress;

    static Float3 safe_rgb(Float3 x)
    {
        return ite(finite(x.x)&finite(x.y)&finite(x.z), clamp(x, make_float3(0.f), make_float3(65504.f)), make_float3(0.f));
    }

    static Float4 display_color(Float3 rgb)
    {
        rgb=safe_rgb(rgb);
        rgb=rgb/(1.f+rgb);
        for(U k=0u;k<3u;++k){
            Float v=rgb[k];
            rgb[k]=ite(v<=.0031308f,12.92f*v,1.055f*pow(v,1.f/2.4f)-.055f);
        }
        return make_float4(rgb,1.f);
    }

    static auto coordinates(Float3 d)
    {
        Float3 a = abs(d);
        UInt f = 0u;
        Float2 uv = make_float2(0.f);
        if_((a.x >= a.y) & (a.x >= a.z), [&] {
            uv = make_float2(-d.z, -d.y)/max(a.x, 1e-20f);
            if_(d.x < 0.f, [&] { f = 1u; uv.x = -uv.x; });
        }).else_([&] {
            if_(a.y >= a.z, [&] {
                f = 2u;
                uv = make_float2(d.x, d.z) / max(a.y, 1e-20f);
                if_(d.y < 0.f, [&] { f = 3u; uv.y = -uv.y; });
            }).else_([&] {
                f = 4u;
                uv = make_float2(d.x, -d.y) / max(a.z, 1e-20f);
                if_(d.z < 0.f, [&] { f = 5u; uv.x = -uv.x; });
            });
        });
        return std::pair{f, uv};
    }


    static F3 face_axis(U face, U axis)
    {
        static constexpr float basis[6][3][3] = {
            {{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}, {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
            {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}, {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},
            {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}
        };
        return luisa::make_float3(basis[face][axis][0], basis[face][axis][1], basis[face][axis][2]);
    }


    // Material IDs remain the importer IDs carried by Nanite's clusters.
    struct Materials
    {
        Buffer<F4> data;
        Buffer<I4> textures;
        Buffer<U> pixels;
        Buffer<float> srgb;
        U count=0u,texture_count=0u;

        Materials(Device &gpu,Stream &stream,const std::vector<scene::Material> &materials)
        {
            std::vector<F4> values;
            std::vector<I4> desc;
            std::vector<U> texels;
            std::unordered_map<std::string,U> loaded;
            for (const auto &mat:materials)
            {
                U id=INVALID;
                if (!mat.albedo_path.empty())
                {
                    std::string key=mat.albedo_path+(mat.albedo_srgb?"|srgb":"|linear");
                    if (auto it=loaded.find(key);it!=loaded.end()) id=it->second;
                    else
                    {
                        int w=0,h=0,channels=0;
#ifdef _WIN32
                        FILE *file=_wfopen(std::filesystem::u8path(mat.albedo_path).wstring().c_str(),L"rb");
#else
                        FILE *file=std::fopen(mat.albedo_path.c_str(),"rb");
#endif
                        auto *image=file?stbi_load_from_file(file,&w,&h,&channels,4):nullptr;
                        if (file) std::fclose(file);
                        if (image && w>0 && h>0)
                        {
                            U scale=1u;
                            while (std::max(w,h)/int(scale)>1024) scale*=2u;
                            U width=std::max(1u,U(w)/scale),height=std::max(1u,U(h)/scale);
                            while (texels.size()+size_t(width)*height>32u*1024u*1024u && (width>1u||height>1u))
                            { scale*=2u;width=std::max(1u,U(w)/scale);height=std::max(1u,U(h)/scale); }
                            if (texels.size()+size_t(width)*height<=32u*1024u*1024u)
                            {
                                id=U(desc.size());
                                desc.push_back(luisa::make_uint4(U(texels.size()),width,height,U(mat.albedo_srgb)));
                                for (U y=0u;y<height;++y) for (U x=0u;x<width;++x)
                                {
                                    uint64_t sum[3]{},n=0;
                                    for (U sy=U(uint64_t(y)*U(h)/height);sy<U(uint64_t(y+1u)*U(h)/height);++sy)
                                        for (U sx=U(uint64_t(x)*U(w)/width);sx<U(uint64_t(x+1u)*U(w)/width);++sx)
                                        {auto *p=image+(size_t(sy)*U(w)+sx)*4u;for(U k=0u;k<3u;++k)sum[k]+=p[k];++n;}
                                    n=std::max<uint64_t>(1u,n);
                                    texels.push_back(U(sum[0]/n)|(U(sum[1]/n)<<8u)|(U(sum[2]/n)<<16u));
                                }
                            }
                        }
                        if (image) stbi_image_free(image);
                        loaded.emplace(std::move(key),id);
                    }
                }
                values.push_back(luisa::make_float4(mat.emission[0],mat.emission[1],mat.emission[2],id==INVALID?-1.f:float(id)));
            }
            count=U(values.size());texture_count=U(desc.size());
            data=upload(gpu,stream,values);textures=upload(gpu,stream,desc);pixels=upload(gpu,stream,texels);
            std::vector<float> lookup(256u);
            for(U i=0u;i<256u;++i) {
                float x=float(i)/255.f;
                lookup[i]=x<=.04045f?x/12.92f:std::pow((x+.055f)/1.055f,2.4f);
            }
            srgb=upload(gpu,stream,lookup);
        }

        Float4 material(UInt id) const
        {
            Float4 m=make_float4(0.f,0.f,0.f,-1.f);
            if_(id<count,[&]{m=data->read(id);});
            return m;
        }

        Float3 color(const bvh::Surface &s,Float4 m,Bool model,const bvh::Decoder &decoder) const
        {
            Float3 result=make_float3(0.f);
            if_(model,[&]{
                // Only lit surfaces require the packed UV channels or
                // instance color. Do not fetch them in surface().
                Bool sampled=false;
                if (texture_count) if_(s.textured&(m.w>=0.f)&(m.w<float(texture_count)),[&]{
                    auto v=s.vertices;
                    auto us=decoder.channel3(s.cluster,5u,v.x,v.y,v.z);
                    auto vs=decoder.channel3(s.cluster,6u,v.x,v.y,v.z);
                    Float3 bary=make_float3(1.f-s.bary.x-s.bary.y,s.bary.x,s.bary.y);
                    Float2 tex=make_float2(dot(make_float3(as<float>(us.x),as<float>(us.y),as<float>(us.z)),bary),
                        dot(make_float3(as<float>(vs.x),as<float>(vs.y),as<float>(vs.z)),bary));
                    if_(finite(tex.x)&finite(tex.y),[&]{
                    auto d=textures->read(cast<U>(m.w));
                    Float2 uv=make_float2(tex.x,1.f-tex.y);uv-=floor(uv);
                    auto p=uv*make_float2(cast<float>(d.y),cast<float>(d.z))-.5f;
                    auto cell=floor(p),f=p-cell;
                    Int x=cast<int>(cell.x),y=cast<int>(cell.y),w=cast<int>(d.y),h=cast<int>(d.z);
                    result=make_float3(0.f);
                    for (U k=0u;k<4u;++k)
                    {
                        Int ix=x+int(k&1u),iy=y+int(k>>1u);
                        ix=ite(ix<0,w-1,ite(ix>=w,0,ix));iy=ite(iy<0,h-1,ite(iy>=h,0,iy));
                        UInt q=pixels->read(d.x+cast<U>(iy)*d.y+cast<U>(ix));
                        Float3 v=make_float3(cast<float>(q&255u),cast<float>((q>>8u)&255u),cast<float>((q>>16u)&255u))/255.f;
                        if_(d.w!=0u,[&]{v=make_float3(srgb->read(q&255u),srgb->read((q>>8u)&255u),srgb->read((q>>16u)&255u));});
                        result+=v*(k&1u?f.x:1.f-f.x)*(k&2u?f.y:1.f-f.y);
                    }
                    sampled=true;
                    });
                });
                if_(!sampled,[&]{result=decoder.colors->read(s.instance).xyz();});
            }).else_([&]{
                UInt hash=s.instance*0x9e3779b9u+1u;
                hash^=hash>>16u;hash*=0x7feb352du;hash^=hash>>15u;
                result=make_float3(cast<float>(hash&255u),cast<float>((hash>>8u)&255u),cast<float>((hash>>16u)&255u))/255.f*.8f+.2f;
            });
            return result;
        }
    };
}

class Cubemap
{
private:
    using U = uint32_t;
    using F3 = luisa::float3;
    using Image = luisa::compute::Image<float>;
    using HitImage = luisa::compute::Image<U>;
    using Clock = std::chrono::steady_clock;

    static constexpr U INVALID = bvh::INVALID;
    static constexpr U SIDE = cubemap::SIDE, SUN_SIDE = cubemap::SUN_SIDE, STEP = cubemap::STEP;
    bvh::Decoder _decoder;
    bvh::Geometry _geometry;
    cubemap::Materials _materials;
    bvh::Tracer _tracer;
    Image _image, _preview_color;
    HitImage _cube,_sun;

    HitImage _preview;
    std::array<HitImage,2> _reflection_seeds;
    luisa::compute::Buffer<luisa::uint4> _linear;
    luisa::compute::Buffer<U> _blocker_cache;
    static constexpr U BLOCKER_CACHE_SIZE=65536u;
    U _hint_slots=0u,_seed_index=0u;
    bool _seeds_valid=false,_wavefront=false;
    nanite_renderer *_renderer=nullptr;
    std::unique_ptr<nanite_detail::BasicFrameTargets> _planar;
    nanite_detail::BasicFrameExecutionState _planar_state;
    nanite_camera _planar_camera{};
    bool _planar_valid=false;
    // One entry per screen pixel at most. Only ambiguous shadow receivers
    // enter this queue; no CPU readback or camera-dependent allocations.
    luisa::compute::Buffer<luisa::uint2> _shadow_pixels;
    luisa::compute::Buffer<U> _shadow_count,_sun_fallback_indices,_sun_results,_legacy_pixels,_sun_work;
    luisa::compute::Buffer<U> _sun_sorted,_sun_sort_counts,_sun_sort_offsets;
    // Directional-only correction records hold the original receiver and
    // both fully shaded pixel colors. The ray kernel just picks a color.
    luisa::compute::Buffer<luisa::uint4> _sun_records,_emitter_records;
    luisa::compute::Buffer<luisa::float4> _face_directions,_sun_constants;
    static constexpr U EMITTER_WORDS=11u,SUN_WORDS=5u,SHADOW_COUNTERS=10u;
    static constexpr U SIMPLE_COUNT=8u,COMPLEX_COUNT=9u,SORT_BUCKETS=64u,SORT_FLAG=0x80000000u;
    bool _sun_sort_enabled=false;
    U _sun_capacity=0u,_emitter_capacity=0u;
    bool _cached_face_directions=false;
    luisa::compute::IndirectDispatchBuffer _shadow_args,_sun_args,_sun_complex_args,_sun_fallback_args,_legacy_args;
    luisa::compute::Shader1D<> _shadow_reset,_sun_sort_reset,_sun_sort_histogram,_sun_sort_prefix,_sun_sort_scatter;
    luisa::compute::Shader1D<luisa::compute::IndirectDispatchBuffer,luisa::compute::IndirectDispatchBuffer,luisa::compute::IndirectDispatchBuffer,luisa::compute::IndirectDispatchBuffer,luisa::compute::IndirectDispatchBuffer> _shadow_prepare;
    luisa::compute::Shader1D<Image,F3,F3,F3,U> _sun_correct,_sun_complex,_sun_fallback;

    using CaptureShader = luisa::compute::Shader2D<F3,F3,F3,F3,U,U,U>;
    using SunShader = luisa::compute::Shader2D<F3,F3,F3,F3,U>;
    using ExactShader = luisa::compute::Shader2D<Image,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    CaptureShader _capture;
    SunShader _capture_sun;
    luisa::compute::Shader1D<F3> _prepare_sun_rays;
    luisa::compute::Shader1D<F3,F3> _prepare_sun_constants;
    luisa::compute::Shader2D<Image,F3,F3,F3,F3,F3,F3,F3,F3,U,U,U,U> _direct,_direct_coherent;
    bool _coherent_available=false,_use_coherent=false;
    using CorrectionShader = luisa::compute::Shader1D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    CorrectionShader _shadow_correct,_legacy_correct;
    ExactShader _trace_exact;
    using PrimaryShader=luisa::compute::Shader2D<Image,F3,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    PrimaryShader _primary_exact;
    using SeedShader=luisa::compute::Shader2D<HitImage,HitImage,HitImage,F3,F3,F3,F3,U,U,U,U>;
    SeedShader _seed_reflections;
    using ReflectedShader=luisa::compute::Shader2D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,U,U,U,U>;
    ReflectedShader _finish_reflections;
    luisa::compute::Event _done;
    bool _inflight=false, _exact_valid=false;
    bool _sun_atlas_pending=true;
    U _sun_atlas_ready=0u;
    U _faces=0u, _light_faces=0u, _cube_row=0u, _cube_atlas=INVALID;
    U _sun_rows=0u, _sun_slots=0u,_sun_key_bits=0u,_sun_key_mask=0u;
    F3 _probe, _sun_f{}, _sun_r{}, _sun_u{};
    float _azimuth=-1000.f, _elevation=-1000.f;
    float _radius, _bias;
    Clock::time_point _last_motion=Clock::now(),_last_sun_change=Clock::now();
    std::optional<cubemap::Settings> _previous;

    struct Lighting
    {
        luisa::compute::Float3 sun,f,r,u;
        luisa::compute::UInt flags,faces,lights;
        luisa::compute::Bool model;
    };

    static luisa::compute::Float3 pixel_ray(luisa::compute::UInt2 xy,luisa::uint2 size,
        luisa::compute::Float3 f,luisa::compute::Float3 r,luisa::compute::Float3 u)
    {
        using namespace luisa::compute;
        auto p=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)/
            make_float2(float(size.x),float(size.y))*2.f-1.f;
        return normalize(f+p.x*r-p.y*u);
    }

    static luisa::compute::Float3 face_direction(luisa::compute::UInt face,luisa::compute::Float2 uv)
    {
        using namespace luisa::compute;
        Float3 d=make_float3(1.f,-uv.y,-uv.x);
        if_(face==1u,[&]{d=make_float3(-1.f,-uv.y,uv.x);});
        if_(face==2u,[&]{d=make_float3(uv.x,1.f,uv.y);});
        if_(face==3u,[&]{d=make_float3(uv.x,-1.f,-uv.y);});
        if_(face==4u,[&]{d=make_float3(uv.x,-uv.y,1.f);});
        if_(face==5u,[&]{d=make_float3(-uv.x,-uv.y,-1.f);});
        return normalize(d);
    }

    luisa::compute::Float3 sample_face_direction(luisa::compute::UInt face,luisa::compute::UInt2 pos) const {
        using namespace luisa::compute;
        if(_cached_face_directions)return _face_directions->read((face*SIDE+pos.y)*SIDE+pos.x).xyz();
        return face_direction(face,(cast<luisa::float2>(pos)+.5f)*(2.f/float(SIDE))-1.f);
    }

    luisa::compute::UInt4 probe_sample(luisa::compute::Float3 p,luisa::compute::Float3 direction,luisa::compute::UInt faces)
    {
        using namespace luisa::compute;
        Float3 lo=bvh::constant(_geometry.lo),hi=bvh::constant(_geometry.hi);
        Float enter=-1e30f,exit=1e30f;Bool inside=true;
        for (U a=0u;a<3u;++a)
        {
            if_(abs(direction[a])>1e-7f,[&]{
                Float t0=(lo[a]-p[a])/direction[a],t1=(hi[a]-p[a])/direction[a];
                enter=max(enter,min(t0,t1));exit=min(exit,max(t0,t1));
            }).else_([&]{inside=inside&(p[a]>=lo[a])&(p[a]<=hi[a]);});
        }
        Float t=ite(enter>1e-6f,enter,exit);
        Float3 d=direction;
        if_(inside&(exit>=max(enter,0.f))&(t<1e29f),[&]{
            auto q=p+direction*max(t,0.f)-bvh::constant(_probe);
            if_(dot(q,q)>1e-12f,[&]{d=q;});
        });
        auto [face,uv]=cubemap::coordinates(d);
        UInt4 result=make_uint4(INVALID);
        if_(face<faces,[&]{
            auto xy=cast<luisa::uint2>(clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u))));
            result=_cube->read(make_uint2(face*SIDE+xy.x,xy.y));
            result.w=face*SIDE*SIDE+xy.y*SIDE+xy.x;
        });
        return result;
    }

    luisa::compute::Float2 sun_extent(luisa::compute::Float3,luisa::compute::Float3) const {
        return _sun_constants->read(0u).xy();
    }

    luisa::compute::UInt2 sun_caster(luisa::compute::UInt4 caster) const
    {
        using namespace luisa::compute;
        if(_sun_slots) {
            UInt2 result=make_uint2(INVALID);
            if_(caster.y!=INVALID,[&]{
                UInt key=_sun_key_bits?caster.y&_sun_key_mask:caster.y;
                result=_geometry.sun_atlas.pair_count?_geometry.sun_atlas.identity(key):make_uint2(key/_sun_slots,key%_sun_slots);
            });
            return result;
        }
        return make_uint2(caster.z,caster.y);
    }

    luisa::compute::UInt2 sun_hint(luisa::compute::Float3 position,const Lighting &light)
    {
        using namespace luisa::compute;
        UInt2 hint=make_uint2(INVALID);
        if_((light.flags&2u)!=0u,[&]{
            auto delta=position-(bvh::constant(_probe)-light.f*(2.f*_radius));
            auto uv=make_float2(dot(delta,light.r),-dot(delta,light.u))/sun_extent(light.r,light.u);
            auto pixel=floor((uv*.5f+.5f)*float(SUN_SIDE));
            if_((pixel.x>=0.f)&(pixel.y>=0.f)&(pixel.x<float(SUN_SIDE))&(pixel.y<float(SUN_SIDE)),[&]{
                hint=sun_caster(_sun->read(cast<luisa::uint2>(pixel)));
            });
        });
        return hint;
    }

    luisa::compute::UInt2 source_hint(luisa::compute::Float3 delta,luisa::compute::UInt index,luisa::compute::UInt flags)
    {
        using namespace luisa::compute;
        UInt2 hint=make_uint2(INVALID);
        if_(index<((flags>>2u)&7u),[&]{
            auto [face,uv]=cubemap::coordinates(delta);
            auto xy=cast<luisa::uint2>(clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u))));
            hint=_cube->read(make_uint2(face*SIDE+xy.x,(index+1u)*SIDE+xy.y)).xy();
        });
        return hint;
    }

    luisa::compute::UInt2 sun_query(luisa::compute::Float3 origin,const Lighting &light,luisa::compute::Float2 *position=nullptr) const
    {
        using namespace luisa::compute;
        auto p=origin-bvh::constant(_probe);
        auto uv=make_float2(dot(p,light.r),-dot(p,light.u))/sun_extent(light.r,light.u);
        using Atlas=bvh::SunAtlas;
        auto grid=(uv*.5f+.5f)*float(Atlas::SIDE);
        if(position)*position=grid;
        UInt cell=INVALID;
        if_((grid.x>=0.f)&(grid.y>=0.f)&(grid.x<float(Atlas::SIDE))&(grid.y<float(Atlas::SIDE)),[&]{
            auto fine=min(cast<luisa::uint2>(grid*float(Atlas::SUB)),make_uint2(Atlas::SIDE*Atlas::SUB-1u));
            cell=(fine.y/Atlas::SUB)*Atlas::SIDE+fine.x/Atlas::SUB+
                ((fine.y%Atlas::SUB)*Atlas::SUB+fine.x%Atlas::SUB)*Atlas::ROOTS;
        });
        return make_uint2(cell,as<U>(dot(p,light.f)));
    }

    enum class ShadowQuality { Map, Classify, Hybrid, Exact, Emitter };
    struct ShadowWork {
        luisa::compute::Bool sun=false,emitter=false,bounds_valid=true;
        luisa::compute::Float3 lit_direct=luisa::compute::make_float3(0.f),
            upper_direct=luisa::compute::make_float3(0.f),lit_upper_direct=luisa::compute::make_float3(0.f);
        luisa::compute::UInt4 receiver=luisa::compute::make_uint4(0u),interval=luisa::compute::make_uint4(0u),
            sun_projection=luisa::compute::make_uint4(INVALID);
        luisa::compute::Bool simple_sun=false;
        luisa::compute::Float4 lit=luisa::compute::make_float4(0.f),shaded=luisa::compute::make_float4(0.f),
            geom_lod=luisa::compute::make_float4(0.f),factors=luisa::compute::make_float4(0.f);
        luisa::compute::Float3 sun_base=luisa::compute::make_float3(0.f),sun_lit=luisa::compute::make_float3(0.f),
            albedo=luisa::compute::make_float3(0.f),emission=luisa::compute::make_float3(0.f),reflected=luisa::compute::make_float3(0.f);
        luisa::compute::Float fresnel=0.f;
        luisa::compute::UInt uncertain_lights=0u;
        luisa::compute::UInt4 hint_ids=luisa::compute::make_uint4(INVALID),hint_slots=luisa::compute::make_uint4(INVALID);
    };

    // There is no shadow-map texel size in the ray bias. The receiver is
    // reconstructed on its triangle; only floating-point precision and
    // the receiver's actual simplification error warrant a tolerance.
    luisa::compute::Float shadow_epsilon(const bvh::Surface &s) const
    {
        using namespace luisa::compute;
        auto p=abs(s.position);
        return max(.25f*_bias,2e-6f*max(p.x,max(p.y,p.z)));
    }

    template<bool ManyHints=false,bool Cache=false>
    luisa::compute::Float shadow_ray(const bvh::Surface &surface,
        luisa::compute::Float3 toward_light,luisa::compute::Float limit,
        luisa::compute::UInt2 hint,
        luisa::compute::UInt4 ids=luisa::compute::make_uint4(INVALID),
        luisa::compute::UInt4 slots=luisa::compute::make_uint4(INVALID),
        luisa::compute::UInt source=luisa::compute::UInt(0u))
    {
        using namespace luisa::compute;
        Float eps=shadow_epsilon(surface);
        Float incidence=max(dot(surface.geometric,toward_light),.001f);
        Float same_min=eps+surface.lod_error/incidence;
        if constexpr(Cache)if(_hint_slots){
            // Hash collisions are harmless: a stored blocker is intersected
            // with the current ray, and a miss never certifies visibility.
            auto p=cast<luisa::int3>(clamp(floor((surface.position-bvh::constant(_probe))*(128.f/_radius)),
                make_float3(-32768.f),make_float3(32767.f)));
            UInt key=(as<U>(p.x)*73856093u^as<U>(p.y)*19349663u^as<U>(p.z)*83492791u^source*2654435761u)&(BLOCKER_CACHE_SIZE-1u);
            auto hit=_tracer.trace<true,ManyHints>(surface.position,toward_light,max(limit-eps,0.f),surface.id,surface.instance,hint,[&]{
                UInt q=_blocker_cache->atomic(key).fetch_add(0u);
                return ite(q==INVALID,make_uint2(INVALID),make_uint2(q/_hint_slots,q%_hint_slots));
            },Bool(false),eps,same_min,ids,slots);
            if_((hit.id!=INVALID)&((hit.id!=hint.x)|(hit.instance!=hint.y)),[&]{
                _blocker_cache->atomic(key).exchange(hit.id*_hint_slots+hit.instance);
            });
            return ite(hit.id==INVALID,1.f,0.f);
        }
        auto hit=_tracer.trace<true,ManyHints>(surface.position,toward_light,max(limit-eps,0.f),
            surface.id,surface.instance,hint,nullptr,Bool(false),eps,same_min,ids,slots);
        return ite(hit.id==INVALID,1.f,0.f);
    }

    // Use the shadow map for broad uniform regions while moving. For
    // mixed or fractional cells, check the exact ray. A missed candidate
    // is never taken as proof of light: BVH traversal continues to any hit.
    // The unified exact pass bypasses the map classification entirely.
    template<bool ManyHints=false>
    luisa::compute::Float sun_shadow_ray(const bvh::Surface &surface,const Lighting &light,
        luisa::compute::UInt2 hint,luisa::compute::UInt4 ids=luisa::compute::make_uint4(INVALID),
        luisa::compute::UInt4 slots=luisa::compute::make_uint4(INVALID))
    {
        using namespace luisa::compute;
        Float visible=1.f;
        auto ordinary=[&]{
            UInt2 candidate=hint;
            if_(candidate.x==INVALID,[&]{candidate=sun_hint(surface.position,light);});
            visible=shadow_ray<ManyHints,true>(surface,-light.f,Float(1e30f),candidate,ids,slots,UInt(4u));
        };
        if(_geometry.sun_atlas.enabled()) {
            if_((light.flags>>8u)!=0u,[&]{
                Float eps=shadow_epsilon(surface),self_min=eps+surface.lod_error/max(dot(surface.geometric,-light.f),.001f);
                Float2 grid=make_float2(0.f);auto query=sun_query(surface.position,light,&grid);
                UInt result=2u;
                if_(query.x!=INVALID,[&]{
                    auto entry=_geometry.sun_atlas.entry(query.x);
                    result=_tracer.sun_certificate(entry,surface.id,surface.instance,eps,self_min,as<float>(query.y));
                    if_(result==2u,[&]{
                        if_((entry.y&(bvh::SunAtlas::GROUPED|bvh::SunAtlas::INCOMPLETE))==0u,[&]{
                            result=_tracer.sun_cell_simple(surface.position,surface.id,surface.instance,eps,self_min,entry,query.x,as<float>(query.y),grid);
                        }).else_([&]{result=_tracer.sun_cell<true>(surface.position,surface.id,surface.instance,eps,self_min,query.x,as<float>(query.y),grid);});
                    });
                });
                if_(result>=2u,[&]{ordinary();}).else_([&]{visible=cast<float>(result);});
            }).else_([&]{ordinary();});
        } else ordinary();
        return visible;
    }

    template<ShadowQuality Quality,typename Trace>
    luisa::compute::Float resolve_shadow(luisa::compute::Float result,
        luisa::compute::Float minimum,luisa::compute::Float maximum,Trace trace,luisa::compute::Bool *uncertain)
    {
        using namespace luisa::compute;
        auto mixed=(minimum<.99999f)&(maximum>.00001f);
        if constexpr(Quality==ShadowQuality::Hybrid) {
            if_(mixed,[&]{result=trace();});
        } else if constexpr(Quality==ShadowQuality::Classify) {
            *uncertain=*uncertain|mixed;
        }
        return clamp(result,0.f,1.f);
    }

    template<ShadowQuality Quality>
    luisa::compute::Float sun_map_visibility(const bvh::Surface &surface,const Lighting &light,luisa::compute::Bool *uncertain=nullptr)
    {
        using namespace luisa::compute;
        auto p=surface.position,n=surface.geometric;
        auto projection=_sun_constants->read(0u);
        auto extent=projection.xy(),texel=projection.zw();
        Float footprint=max(texel.x,texel.y);
        Float incidence=max(-dot(n,light.f),0.f);
        // Use the same light-space origin as the bake. Moving the receiver
        // sideways before choosing the texel can sample a different roof tile.
        auto delta=p-(bvh::constant(_probe)-light.f*(2.f*_radius));
        auto uv=make_float2(dot(delta,light.r),-dot(delta,light.u))/extent;
        auto pixel=(uv*.5f+.5f)*float(SUN_SIDE)-.5f;
        auto cell=floor(pixel),frac=pixel-cell;
        Float depth=dot(delta,light.f);
        // Compare signed distance to the receiver plane in world units.
        // This is the receiver-plane depth correction without a division
        // by the light incidence (which made flat grazing surfaces shadow
        // themselves). The signs follow the bake's +right, -up texel axes.
        Float2 plane=make_float2(dot(n,light.r),-dot(n,light.u))*texel;
        Float numerical=max(3.f*_bias*incidence,
            1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
        // A same-instance caster may be on a neighboring curved triangle
        // or the original rather than the displayed Nanite cut. Bound
        // the additional geometric tolerance in world units.
        Float self_bias=surface.lod_error;
        if constexpr(Quality==ShadowQuality::Map)
            self_bias=min(surface.lod_error,2.f*footprint)+min(footprint,4.f*footprint*incidence);
        Float transition=min(.20f*footprint,2.f*footprint*incidence);
        Float result=0.f,minimum=1.f,maximum=0.f,best_weight=-1.f;
        UInt4 ids=make_uint4(INVALID),slots=make_uint4(INVALID);
        UInt2 hint=make_uint2(INVALID);
        for(U k=0u;k<4u;++k) {
            Float2 q=cell+make_float2(float(k&1u),float(k>>1u));
            Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
            Float v=1.f;
            if_((q.x>=0.f)&(q.y>=0.f)&(q.x<float(SUN_SIDE))&(q.y<float(SUN_SIDE)),[&]{
                auto caster=_sun->read(cast<luisa::uint2>(q));
                Float stored=as<float>(caster.x);
                Float separation=fma(depth-stored,incidence,dot(q-pixel,plane));
                UInt id=INVALID,slot=INVALID;
                if constexpr(Quality==ShadowQuality::Hybrid){
                    auto identity=sun_caster(caster);id=identity.x;slot=identity.y;
                }else if(_sun_key_bits){
                    // Classify needs only validity and the instance slot.
                    // Both fit in the compact map without a pair-table read.
                    id=caster.y;slot=caster.y>>_sun_key_bits;
                }else {
                    auto identity=sun_caster(caster);id=identity.x;slot=identity.y;
                }
                Bool same=slot==surface.instance;
                // At a curved surface the extrapolated tangent may lie
                // behind the actual neighboring triangle. A sample behind
                // the receiver cannot certify a same-instance blocker.
                separation=ite(same,min(separation,(depth-stored)*incidence),separation);
                Float bias=numerical+ite(same,self_bias,0.f);
                // Soften only the uncertain contact band on the same
                // surface. A separate occluder keeps the original PCF test.
                Float contact=1.f-clamp((separation-bias)/max(transition,1e-8f),0.f,1.f);
                v=ite(id==INVALID,1.f,ite(same,contact,ite(separation<=bias,1.f,0.f)));
                if constexpr(Quality==ShadowQuality::Hybrid) if_(v<.99999f,[&]{
                    ids[k]=id;slots[k]=slot;
                    if_(w>best_weight,[&]{hint=make_uint2(id,slot);best_weight=w;});
                });
            });
            minimum=min(minimum,v);maximum=max(maximum,v);
            result+=w*v;
        }
        return resolve_shadow<Quality>(result,minimum,maximum,[&]{
            return sun_shadow_ray<true>(surface,light,hint,ids,slots);
        },uncertain);
    }

    template<ShadowQuality Quality>
    luisa::compute::Float sun_visibility(const bvh::Surface &surface,const Lighting &light,luisa::compute::Bool *uncertain=nullptr,ShadowWork *work=nullptr)
    {
        using namespace luisa::compute;
        Float visibility=1.f;UInt certified=2u;
        if(_geometry.sun_atlas.enabled())if_((light.flags>>8u)!=0u,[&]{
            Float2 grid=make_float2(0.f);auto q=sun_query(surface.position,light,&grid);
            Float eps=shadow_epsilon(surface),self_min=eps+surface.lod_error/max(dot(surface.geometric,-light.f),.001f);
            if constexpr(Quality==ShadowQuality::Classify)if(work){
                work->sun_projection=make_uint4(q.x,q.y,as<U>(grid.x),as<U>(grid.y));
                work->interval.x=as<U>(eps);work->interval.y=as<U>(self_min);
            }
            if_(q.x!=INVALID,[&]{
                auto entry=_geometry.sun_atlas.entry(q.x);
                certified=_tracer.sun_certificate(entry,surface.id,surface.instance,eps,self_min,as<float>(q.y));
                if constexpr(Quality==ShadowQuality::Classify)if(work)
                    work->simple_sun=(entry.y&(bvh::SunAtlas::GROUPED|bvh::SunAtlas::INCOMPLETE))==0u;
            });
        });
        if_(certified==2u,[&]{visibility=sun_map_visibility<Quality>(surface,light,uncertain);})
            .else_([&]{visibility=cast<float>(certified);});
        return visibility;
    }

    template<ShadowQuality Quality>
    luisa::compute::Float source_visibility(const bvh::Surface &surface,luisa::compute::Float3 source,luisa::compute::UInt index,luisa::compute::Bool *uncertain=nullptr,luisa::compute::UInt2 *selected=nullptr)
    {
        using namespace luisa::compute;
        auto delta=surface.position-source,normal=surface.geometric;
        Float distance=length(delta);
        auto direction=delta/max(distance,1e-8f);
        Float incidence=max(-dot(normal,direction),0.f);
        Float footprint=distance*(2.f/float(SIDE));
        Float numerical=max(max(4.f*_bias,distance*.0005f)*incidence,
            1e-6f*max(abs(surface.position.x),max(abs(surface.position.y),abs(surface.position.z))));
        Float self_bias=surface.lod_error;
        if constexpr(Quality==ShadowQuality::Map)
            self_bias=min(surface.lod_error,2.f*footprint)+min(footprint,4.f*footprint*incidence);
        Float transition=min(.20f*footprint,2.f*footprint*incidence);
        auto [face,uv]=cubemap::coordinates(delta);
        auto pixel=(uv*.5f+.5f)*float(SIDE)-.5f;
        auto cell=floor(pixel),frac=pixel-cell;
        Float result=0.f,minimum=1.f,maximum=0.f,best_weight=-1.f;
        UInt4 ids=make_uint4(INVALID),slots=make_uint4(INVALID);
        UInt2 hint=make_uint2(INVALID);
        for(U k=0u;k<4u;++k) {
            auto pos=clamp(cell+make_float2(float(k&1u),float(k>>1u)),make_float2(0.f),make_float2(float(SIDE-1u)));
            auto ray=sample_face_direction(face,cast<luisa::uint2>(pos));
            auto caster=_cube->read(make_uint2(face*SIDE+cast<U>(pos.x),(index+1u)*SIDE+cast<U>(pos.y)));
            Float stored=as<float>(caster.z);
            // The plane comparison works for both perspective and
            // orthographic light rays, without division at grazing angles.
            Float separation=dot(normal,ray*stored-delta);
            Bool same=caster.y==surface.instance;
            separation=ite(same,min(separation,(distance-stored)*incidence),separation);
            Float bias=numerical+ite(same,self_bias,0.f);
            Float contact=1.f-clamp((separation-bias)/max(transition,1e-8f),0.f,1.f);
            Float v=ite(caster.x==INVALID,1.f,ite(same,contact,ite(separation<=bias,1.f,0.f)));
            Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
            if constexpr(Quality==ShadowQuality::Hybrid||Quality==ShadowQuality::Classify) {
                if(Quality==ShadowQuality::Hybrid||selected)if_(v<.99999f,[&]{
                    if constexpr(Quality==ShadowQuality::Hybrid){ids[k]=caster.x;slots[k]=caster.y;}
                    if_(w>best_weight,[&]{hint=caster.xy();best_weight=w;});
                });
            }
            minimum=min(minimum,v);maximum=max(maximum,v);
            result+=w*v;
        }
        if_((cell.x<0.f)|(cell.y<0.f)|(cell.x>=float(SIDE-1u))|(cell.y>=float(SIDE-1u)),[&]{maximum=1.f;});
        if constexpr(Quality==ShadowQuality::Classify)if(selected)*selected=hint;
        return resolve_shadow<Quality>(result,minimum,maximum,[&]{
            return shadow_ray<true>(surface,-direction,distance,hint,ids,slots);
        },uncertain);
    }

    template<ShadowQuality Quality=ShadowQuality::Hybrid>
    luisa::compute::Float3 diffuse(const bvh::Surface &surface,const Lighting &lights,ShadowWork *work=nullptr,luisa::compute::UInt cached_sun=luisa::compute::UInt(INVALID))
    {
        using namespace luisa::compute;
        auto mat=surface.material_data;
        Float3 incoming=make_float3(0.f),lit_incoming=make_float3(0.f),upper=make_float3(0.f),lit_upper=make_float3(0.f);
        if_((lights.flags&1u)!=0u,[&]{
            Float cosine=max(dot(surface.normal,-lights.f),0.f);
            if_((cosine>0.f)&(dot(surface.geometric,-lights.f)>0.f),[&]{
                Float visibility=1.f;
                if constexpr(Quality==ShadowQuality::Exact)
                    visibility=sun_shadow_ray(surface,lights,make_uint2(INVALID));
                else if constexpr(Quality==ShadowQuality::Classify) {
                    if_((lights.flags&2u)!=0u,[&]{visibility=sun_visibility<Quality>(surface,lights,&work->sun,work);});
                    if_(work->sun,[&]{lit_incoming=lights.sun*(cosine/cubemap::PI);visibility=0.f;});
                } else if constexpr(Quality==ShadowQuality::Emitter){
                    if_(cached_sun!=INVALID,[&]{visibility=cast<float>(cached_sun);}).else_([&]{
                        if_((lights.flags&2u)!=0u,[&]{Bool ignored=false;visibility=sun_visibility<ShadowQuality::Classify>(surface,lights,&ignored);});
                    });
                } else if_((lights.flags&2u)!=0u,[&]{visibility=sun_visibility<Quality>(surface,lights);});
                incoming+=lights.sun*(cosine*visibility/cubemap::PI);
                if constexpr(Quality==ShadowQuality::Classify){upper=incoming;lit_upper=lit_incoming;}
            });
        });
        if constexpr(Quality==ShadowQuality::Classify)if(_emitter_capacity){work->sun_base=incoming;work->sun_lit=lit_incoming;}
        if(_geometry.light_count) {
            ArrayVar<Float3,4> positions,normals,flux;
            ArrayVar<Float,4> areas;
            for(U k=0u;k<_geometry.light_count;++k) {
                const auto &s=_geometry.lights[k];
                positions[k]=bvh::constant(s.position);normals[k]=bvh::constant(s.normal);
                flux[k]=bvh::constant(s.flux);areas[k]=s.area;
            }
            for(auto k:dynamic_range(min(lights.lights,_geometry.light_count))) {
                auto source=positions[k],d=source-surface.position;
                Float d2=dot(d,d),nd=dot(surface.normal,d),gd=dot(surface.geometric,d);
                if_((d2>_bias*_bias)&(nd>0.f)&(gd>0.f),[&]{
                    Float sd=abs(dot(normals[k],d));
                    Float vis=1.f;
                    Bool emitter_uncertain=false;
                    if constexpr(Quality==ShadowQuality::Exact) {
                        Float dist=sqrt(d2);
                        vis=shadow_ray<false,true>(surface,d/dist,dist,source_hint(-d,k,lights.flags),make_uint4(INVALID),make_uint4(INVALID),k);
                    } else if constexpr(Quality==ShadowQuality::Classify) {
                        UInt2 hint=make_uint2(INVALID);
                        vis=source_visibility<Quality>(surface,source,k,&emitter_uncertain,_emitter_capacity?&hint:nullptr);
                        if_(emitter_uncertain,[&]{
                            vis=0.f;work->emitter=true;
                            if(_emitter_capacity){work->uncertain_lights|=1u<<k;work->hint_ids[k]=hint.x;work->hint_slots[k]=hint.y;}
                        });
                    } else if constexpr(Quality==ShadowQuality::Emitter)vis=source_visibility<ShadowQuality::Hybrid>(surface,source,k);
                    else vis=source_visibility<Quality>(surface,source,k);
                    auto term=flux[k]*(nd*sd*vis/(d2*cubemap::PI*max(d2+areas[k]/cubemap::PI,_bias*_bias)));
                    incoming+=term;
                    if constexpr(Quality==ShadowQuality::Classify){
                        Float factor=nd*sd*ite(emitter_uncertain,1.f,vis)/(d2*cubemap::PI*max(d2+areas[k]/cubemap::PI,_bias*_bias));
                        auto high=flux[k]*factor;
                        if(_emitter_capacity)work->factors[k]=factor;
                        upper+=high;
                        if_(work->sun,[&]{lit_incoming+=term;lit_upper+=high;});
                    }
                });
            }
        }
        Float3 result=make_float3(0.f);
        Bool lit=(incoming.x>0.f)|(incoming.y>0.f)|(incoming.z>0.f);
        if constexpr(Quality==ShadowQuality::Classify) {
            Bool alt=work->sun&((lit_incoming.x>0.f)|(lit_incoming.y>0.f)|(lit_incoming.z>0.f));
            if_(lit|alt|work->emitter,[&]{
                auto color=_materials.color(surface,mat,lights.model,_decoder);
                if(_emitter_capacity)work->albedo=color;
                if_(lit,[&]{result=color*incoming;});
                if_(alt,[&]{work->lit_direct=cubemap::safe_rgb(color*lit_incoming);});
                if_(work->emitter,[&]{
                    auto high=color*upper;auto high_lit=color*lit_upper;
                    for(U k=0;k<3u;++k)work->bounds_valid=work->bounds_valid&bvh::finite(high[k])&bvh::finite(high_lit[k])&
                        bvh::finite(color[k])&(color[k]>=0.f)&(upper[k]>=incoming[k]);
                    work->upper_direct=cubemap::safe_rgb(high);
                    if_(work->sun,[&]{work->lit_upper_direct=cubemap::safe_rgb(high_lit);});
                });
            });
        } else if_(lit,[&]{result=_materials.color(surface,mat,lights.model,_decoder)*incoming;});
        return cubemap::safe_rgb(result);
    }

    static luisa::compute::Float3 reflected_direction(const bvh::Surface &s,luisa::compute::Float3 ray)
    {
        using namespace luisa::compute;
        Float3 n=s.normal;
        auto r=ray-2.f*dot(ray,n)*n;
        if_((dot(n,-ray)<=1e-5f)|(dot(r,s.geometric)<=0.f),[&]{n=s.geometric;});
        return normalize(ray-2.f*dot(ray,n)*n);
    }

    static luisa::compute::Float3 reflection_origin(const bvh::Surface &s)
    {
        using namespace luisa::compute;
        Float eps=max(1e-5f,1e-6f*max(abs(s.position.x),max(abs(s.position.y),abs(s.position.z))));
        return s.position+s.geometric*eps;
    }

    bvh::Hit reflected_hit(const bvh::Surface &s,luisa::compute::Float3 ray,luisa::compute::UInt faces,
        luisa::compute::UInt2 candidate)
    {
        using namespace luisa::compute;
        auto direction=reflected_direction(s,ray);
        bvh::Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
        if_(dot(direction,s.geometric)>0.f,[&]{
            auto q=_tracer.trace(reflection_origin(s),direction,Float(1e30f),s.id,s.instance,candidate,
                [&]{return probe_sample(s.position,direction,faces).xy();},Bool(true));
            hit.id=q.id;hit.instance=q.instance;hit.distance=q.distance;
        });
        return hit;
    }

    template<ShadowQuality Quality=ShadowQuality::Exact>
    luisa::compute::Float3 reflection(const bvh::Surface &s,luisa::compute::Float3 ray,const Lighting &lights,
        luisa::compute::UInt2 candidate,bvh::Hit &hit)
    {
        using namespace luisa::compute;
        Float3 result=make_float3(0.f);
        hit=reflected_hit(s,ray,lights.faces,candidate);
        if_(hit.id!=INVALID,[&]{
            auto direction=reflected_direction(s,ray);
            _decoder.surface(hit.id,hit.instance,reflection_origin(s)+direction*hit.distance,direction,
                _materials.data,_materials.count,lights.model,((lights.flags&1u)!=0u)|(lights.lights!=0u),
                [&](const bvh::Surface &secondary){result=diffuse<Quality>(secondary,lights)+secondary.material_data.xyz();});
        });
        return cubemap::safe_rgb(result);
    }

    static luisa::compute::Float fresnel_weight(const bvh::Surface &s,luisa::compute::Float3 ray,luisa::compute::Float mirror)
    {
        using namespace luisa::compute;
        Float3 n=s.normal;
        auto d=ray-2.f*dot(ray,n)*n;
        if_((dot(n,-ray)<=1e-5f)|(dot(d,s.geometric)<=0.f),[&]{n=s.geometric;});
        Float x=1.f-clamp(dot(n,-ray),0.f,1.f),x2=x*x;
        return mirror+(1.f-mirror)*x2*x2*x;
    }

    static luisa::compute::Bool same_display_bytes(luisa::compute::Float3 a,luisa::compute::Float3 b)
    {
        using namespace luisa::compute;
        auto lo=cubemap::display_color(a).xyz()*255.f,hi=cubemap::display_color(b).xyz()*255.f;
        // Both monotonic endpoints must be in the same safely interior
        // half-byte interval. This is stronger than the UNORM rounding
        // requirement and does not rely on implementation-specific ties.
        auto minimum=min(lo,hi),maximum=max(lo,hi);
        auto x=floor(minimum*2.f),y=floor(maximum*2.f);
        Bool safe=true;
        for(U k=0;k<3u;++k)safe=safe&((lo[k]==hi[k])|((x[k]==y[k])&((minimum[k]*2.f-x[k])>1e-3f)&((x[k]+1.f-maximum[k]*2.f)>1e-3f)));
        return safe;
    }

    // A secondary surface has camera-independent incident diffuse light.
    // Evaluate its unoccluded bound once, then query only lights which can
    // affect the final displayed pixel. No sampled color is reused.
    luisa::compute::Float3 secondary_radiance(const bvh::Surface &s,const Lighting &lights,
        luisa::compute::Float3 base,luisa::compute::Float fresnel)
    {
        using namespace luisa::compute;
        Float3 emission=s.material_data.xyz(),upper=make_float3(0.f),incoming=make_float3(0.f);
        Float cosine=max(dot(s.normal,-lights.f),0.f);
        if_(((lights.flags&1u)!=0u)&(dot(s.geometric,-lights.f)>0.f),[&]{upper=lights.sun*(cosine/cubemap::PI);})
            .else_([&]{cosine=0.f;});
        ArrayVar<Float,4> factor;
        ArrayVar<Float3,4> positions,flux;
        for(U k=0u;k<_geometry.light_count;++k){
            const auto &l=_geometry.lights[k];positions[k]=bvh::constant(l.position);flux[k]=bvh::constant(l.flux);
            auto d=positions[k]-s.position;Float d2=dot(d,d),nd=dot(s.normal,d),gd=dot(s.geometric,d);
            factor[k]=0.f;
            if_((k<lights.lights)&(d2>_bias*_bias)&(nd>0.f)&(gd>0.f),[&]{
                Float sd=abs(dot(bvh::constant(l.normal),d));
                factor[k]=nd*sd/(d2*cubemap::PI*max(d2+l.area/cubemap::PI,_bias*_bias));
                upper+=flux[k]*factor[k];
            });
        }
        Float3 result=cubemap::safe_rgb(emission);
        if_((upper.x>0.f)|(upper.y>0.f)|(upper.z>0.f),[&]{
            auto color=_materials.color(s,s.material_data,lights.model,_decoder);
            auto high=cubemap::safe_rgb(emission+cubemap::safe_rgb(color*upper));
            Bool valid=true;
            for(U k=0u;k<3u;++k)valid=valid&bvh::finite(upper[k])&bvh::finite(color[k])&bvh::finite(emission[k])&
                (upper[k]>=0.f)&(color[k]>=0.f)&(emission[k]>=0.f);
            // Keep a small outward rounding margin on the arithmetic bound.
            auto bound=min(make_float3(65504.f),high*1.00001f+make_float3(1e-7f));
            if_(!valid|!same_display_bytes(base+result*fresnel,base+bound*fresnel),[&]{
                if_(cosine>0.f,[&]{incoming=lights.sun*(cosine*sun_shadow_ray(s,lights,make_uint2(INVALID))/cubemap::PI);});
                for(U k=0u;k<_geometry.light_count;++k)if_(factor[k]>0.f,[&]{
                    auto d=positions[k]-s.position;Float dist=length(d);
                    Float visible=shadow_ray<false,true>(s,d/dist,dist,source_hint(-d,UInt(k),lights.flags),make_uint4(INVALID),make_uint4(INVALID),UInt(k));
                    incoming+=flux[k]*(factor[k]*visible);
                });
                result=cubemap::safe_rgb(emission+cubemap::safe_rgb(color*incoming));
            });
        });
        return result;
    }

    template<bool Reflective=true,bool Interactive=false,ShadowQuality Quality=ShadowQuality::Hybrid,typename Reflect>
    void shade(luisa::compute::ImageFloat &output,luisa::compute::UInt2 xy,luisa::compute::Float3 eye,
        luisa::compute::Float3 f,luisa::compute::Float3 r,luisa::compute::Float3 u,
        luisa::compute::Float mirror,const Lighting &lights,Reflect reflect,ShadowWork *work=nullptr,luisa::compute::UInt cached_sun=luisa::compute::UInt(INVALID))
    {
        using namespace luisa::compute;
        Float3 rgb=make_float3(0.f),lit_rgb=make_float3(0.f),upper_rgb=make_float3(0.f),lit_upper_rgb=make_float3(0.f);
        Bool need_normal=((lights.flags&1u)!=0u)|(lights.lights!=0u);
        if constexpr(Reflective)need_normal=need_normal|(mirror>0.f);
        _decoder.primary<false,!Reflective>(xy,eye,f,r,u,_materials.data,_materials.count,lights.model,need_normal,[&](const bvh::Surface &s,Float3 ray,Float z){
            auto emission=s.material_data.xyz();
            Float3 direct=make_float3(0.f);
            if constexpr(Interactive) direct=diffuse<Quality>(s,lights,work,cached_sun);
            else if_(mirror!=1.f,[&]{direct=diffuse<Quality>(s,lights,work,cached_sun);});
            rgb=emission+direct;
            Bool reflect_pixel=mirror>0.f;
            if constexpr(Quality==ShadowQuality::Classify) {
                if_(work->emitter,[&]{
                    upper_rgb=emission+work->upper_direct;lit_upper_rgb=emission+work->lit_upper_direct;
                    if(_emitter_capacity){
                        work->receiver=make_uint4(as<U>(s.position.x),as<U>(s.position.y),as<U>(s.position.z),s.id);
                        work->interval.z=s.instance;work->geom_lod=make_float4(s.geometric,s.lod_error);work->emission=emission;
                    }
                });
                if_(work->sun,[&]{
                    lit_rgb=emission+work->lit_direct;
                    work->receiver=make_uint4(as<U>(s.position.x),as<U>(s.position.y),as<U>(s.position.z),s.id);
                    work->interval.z=s.instance;work->interval.w=xy.y*_decoder.buffers.width+xy.x;
                });
            }
            if constexpr(Reflective) if_(reflect_pixel,[&]{
                Float fresnel=fresnel_weight(s,ray,mirror);
                Float3 reflected=make_float3(0.f);
                if constexpr(Interactive) {
                    if_(fresnel>cubemap::PREVIEW_MIN_FRESNEL,[&]{
                        Float w=clamp((fresnel-cubemap::PREVIEW_MIN_FRESNEL)/
                            (cubemap::PREVIEW_FULL_FRESNEL-cubemap::PREVIEW_MIN_FRESNEL),0.f,1.f);
                        auto sample=reflect(s,ray,z);
                        reflected=sample.xyz();
                        fresnel*=w*sample.w;
                    }).else_([&]{fresnel=0.f;});
                }else reflected=reflect(s,ray,z);
                rgb=emission+direct*(1.f-fresnel)+reflected*fresnel;
                if constexpr(Quality==ShadowQuality::Classify){
                    if_(work->sun,[&]{lit_rgb=emission+work->lit_direct*(1.f-fresnel)+reflected*fresnel;});
                    if_(work->emitter,[&]{
                        upper_rgb=emission+work->upper_direct*(1.f-fresnel)+reflected*fresnel;
                        lit_upper_rgb=emission+work->lit_upper_direct*(1.f-fresnel)+reflected*fresnel;
                        if(_emitter_capacity){work->fresnel=fresnel;work->reflected=reflected;}
                    });
                }
            });
        });
        // All ordinary pixels are final. For a directional-only ambiguous
        // receiver the two colors differ solely by the exact binary sun
        // visibility. Keep emitter ambiguity on the original exact path.
        if constexpr(Quality==ShadowQuality::Classify) {
            if_(work->emitter,[&]{
                Bool harmless=work->bounds_valid&same_display_bytes(rgb,upper_rgb);
                if_(work->sun,[&]{harmless=harmless&same_display_bytes(lit_rgb,lit_upper_rgb);});
                work->emitter=!harmless;
            });
            if_(!work->emitter,[&]{
                if_(work->sun&same_display_bytes(rgb,lit_rgb),[&]{work->sun=false;});
                if_(work->sun,[&]{work->shaded=cubemap::display_color(rgb);work->lit=cubemap::display_color(lit_rgb);})
                    .else_([&]{output.write(xy,cubemap::display_color(rgb));});
            });
        } else output.write(xy,cubemap::display_color(rgb));
    }

    luisa::compute::Float4 preview_reflection(luisa::compute::ImageUInt &samples,
        luisa::compute::UInt2 xy,const bvh::Surface &s,luisa::compute::Float depth)
    {
        using namespace luisa::compute;
        auto grid=make_uint2((_decoder.buffers.width+STEP-1u)/STEP,(_decoder.buffers.height+STEP-1u)/STEP);
        auto p=(make_float2(cast<float>(xy.x),cast<float>(xy.y))-float(STEP/2u))/float(STEP);
        auto base=floor(p),frac=p-base;
        Float3 sum=make_float3(0.f);Float total=0.f;
        Float3 fallback=make_float3(0.f);Float fallback_weight=0.f;
        for (U k=0u;k<4u;++k)
        {
            Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
            if_(w>0.f,[&]{
                Int x=clamp(cast<int>(base.x)+int(k&1u),0,cast<int>(grid.x)-1);
                Int y=clamp(cast<int>(base.y)+int(k>>1u),0,cast<int>(grid.y)-1);
                auto c=make_uint2(cast<U>(x),cast<U>(y));
                auto m=samples.read(c);
                Bool compatible=false;
                if_(m.z==s.instance,[&]{
                    auto v=_preview_color->read(c);
                    if_(v.w>0.f,[&]{
                        UInt bits=cast<U>(v.w)-1u;
                        auto n=make_float3(cast<float>(bits&255u),cast<float>((bits>>8u)&255u),cast<float>((bits>>16u)&255u))*(2.f/255.f)-1.f;
                        Float relative=abs(as<float>(m.w)-depth)/max(abs(depth),1e-4f);
                        Float agreement=dot(n,s.normal);
                        compatible=(agreement>.90f)&(relative<.035f);
                        if_(compatible,[&]{sum+=v.xyz()*w;total+=w;});
                        Float soft=w*clamp((agreement-.65f)/.25f,0.f,1.f)*clamp(1.f-relative/.15f,0.f,1.f);
                        fallback+=v.xyz()*soft;fallback_weight+=soft;
                    });
                });
            });
        }
        auto rgb=ite(total>1e-6f,sum/max(total,1e-6f),
            ite(fallback_weight>1e-6f,fallback/max(fallback_weight,1e-6f),make_float3(0.f)));
        return make_float4(rgb,ite((total>1e-6f)|(fallback_weight>1e-6f),1.f,0.f));
    }

    luisa::compute::UInt reserve_shadow(U index,bool coalesce)
    {
        using namespace luisa::compute;
        UInt slot=0u;
        if(coalesce) {
            UInt n=warp_active_count_bits(Bool(true)),prefix=warp_prefix_count_bits(Bool(true)),base=0u;
            if_(warp_is_first_active_lane(),[&]{base=_shadow_count->atomic(index).fetch_add(n);});
            slot=warp_read_first_active_lane(base)+prefix;
        } else slot=_shadow_count->atomic(index).fetch_add(1u);
        return slot;
    }

    void enqueue_shadow(luisa::compute::UInt2 xy,const ShadowWork &work,luisa::compute::UInt flags,bool coalesce)
    {
        using namespace luisa::compute;
        if_(work.sun|work.emitter,[&]{
            UInt pixel=xy.y*_decoder.buffers.width+xy.x,sun_record=INVALID;
            if(_sun_capacity)if_(work.sun&((flags>>8u)!=0u),[&]{
                UInt slot=reserve_shadow(1u,coalesce);
                if_(slot<_sun_capacity,[&]{
                    sun_record=slot;UInt at=slot*SUN_WORDS;
                    _sun_records->write(at,work.receiver);
                    _sun_records->write(at+4u,work.sun_projection);
                    if_(work.simple_sun,[&]{UInt q=reserve_shadow(SIMPLE_COUNT,coalesce);_sun_work->write(q,slot);})
                        .else_([&]{UInt q=reserve_shadow(COMPLEX_COUNT,coalesce);_sun_work->write(_sun_capacity-1u-q,slot);});
                    auto interval=work.interval;interval.w=pixel|ite(work.emitter,0x80000000u,0u);
                    _sun_records->write(at+1u,interval);
                    if_(!work.emitter,[&]{
                        auto bits=[](Float4 v){return make_uint4(as<U>(v.x),as<U>(v.y),as<U>(v.z),as<U>(v.w));};
                        _sun_records->write(at+2u,bits(work.lit));_sun_records->write(at+3u,bits(work.shaded));
                    });
                });
            });
            // Legacy queue is only for missing atlas/record overflow. No
            // stale sun result can ever be consumed by the emitter queue.
            if_(work.sun&(sun_record==INVALID),[&]{
                UInt slot=reserve_shadow(3u,coalesce);_legacy_pixels->write(slot,pixel);
            }).else_([&]{
                if_(work.emitter,[&]{
                    UInt slot=reserve_shadow(0u,coalesce);
                    auto write=[&]{
                        _shadow_pixels->write(slot,make_uint2(pixel,sun_record));
                        if_(sun_record!=INVALID,[&]{(void)reserve_shadow(7u,coalesce);});
                        if(_emitter_capacity){
                            auto bits=[](Float4 v){return make_uint4(as<U>(v.x),as<U>(v.y),as<U>(v.z),as<U>(v.w));};
                            UInt at=slot*EMITTER_WORDS;
                            _emitter_records->write(at,work.receiver);
                            _emitter_records->write(at+1u,bits(work.geom_lod));
                            _emitter_records->write(at+2u,make_uint4(work.interval.z,work.uncertain_lights,as<U>(work.fresnel),0u));
                            _emitter_records->write(at+3u,bits(make_float4(work.sun_base,0.f)));
                            _emitter_records->write(at+4u,bits(make_float4(work.sun_lit,0.f)));
                            _emitter_records->write(at+5u,bits(make_float4(work.albedo,0.f)));
                            _emitter_records->write(at+6u,bits(make_float4(work.emission,0.f)));
                            _emitter_records->write(at+7u,bits(make_float4(work.reflected,0.f)));
                            _emitter_records->write(at+8u,bits(work.factors));
                            _emitter_records->write(at+9u,work.hint_ids);_emitter_records->write(at+10u,work.hint_slots);
                        }
                    };
                    if(_emitter_capacity)if_(slot<_emitter_capacity,[&]{write();}).else_([&]{
                        UInt legacy=reserve_shadow(3u,coalesce);_legacy_pixels->write(legacy,pixel);
                    });else write();
                });
            });
        });
    }

    void publish_sun(luisa::compute::ImageFloat &output,luisa::compute::UInt record,luisa::compute::UInt pixel_flags,luisa::compute::UInt result)
    {
        using namespace luisa::compute;
        if_((pixel_flags&0x80000000u)!=0u,[&]{_sun_results->write(record,result);}).else_([&]{
            auto color=_sun_records->read(record*SUN_WORDS+ite(result==1u,2u,3u));
            auto xy=make_uint2(pixel_flags%_decoder.buffers.width,pixel_flags/_decoder.buffers.width);
            output.write(xy,make_float4(as<float>(color.x),as<float>(color.y),as<float>(color.z),as<float>(color.w)));
        });
    }

    void shaders(luisa::compute::Device &gpu)
    {
        using namespace luisa::compute;
        _prepare_sun_constants=gpu.compile<1>([&](Float3 r,Float3 u){
            auto half=bvh::constant((_geometry.hi-_geometry.lo)*.5f);
            auto ex=max(make_float2(dot(abs(r),half),dot(abs(u),half))*1.01f,make_float2(.001f));
            _sun_constants->write(0u,make_float4(ex,ex*(2.f/float(SUN_SIDE))));
        });
        if(_geometry.sun_atlas.enabled()) _prepare_sun_rays=gpu.compile<1>([&](Float3 direction){
            UInt slot=dispatch_id().x,at=slot*6u;
            auto m=_decoder.transform(slot);
            Float inv=0.f;
            Float3 d=make_float3(0.f),reciprocal=make_float3(0.f),shear=make_float3(0.f);
            UInt axes=0u;
            if_(abs(m.det)>1e-20f,[&]{
                inv=m.inv_det;d=m.local_vector(direction,inv);
                bvh::Ray ray(make_float3(0.f),d);
                reciprocal=ray.inverse;shear=make_float3(ray.sx,ray.sy,ray.sz);
                axes=ray.x|(ray.y<<2u)|(ray.z<<4u);
            });
            _geometry.sun_atlas.rays->write(at,make_float4(m.x,m.a.w));
            _geometry.sun_atlas.rays->write(at+1u,make_float4(m.y,m.b.w));
            _geometry.sun_atlas.rays->write(at+2u,make_float4(m.z,m.c.w));
            _geometry.sun_atlas.rays->write(at+3u,make_float4(d,inv));
            _geometry.sun_atlas.rays->write(at+4u,make_float4(reciprocal,as<float>(axes)));
            _geometry.sun_atlas.rays->write(at+5u,make_float4(shear,0.f));
        });
        _capture=gpu.compile<2>([&](Float3 eye,Float3 f,Float3 r,Float3 u,UInt atlas,UInt face,UInt row){
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            auto d=pixel_ray(xy,luisa::make_uint2(SIDE),f,r,u);
            Float offset=ite(atlas==0u,0.f,_bias);
            auto hit=_tracer.trace(eye+d*offset,d,Float(1e30f),UInt(INVALID),UInt(INVALID),
                make_uint2(INVALID),nullptr,atlas==0u);
            _cube->write(make_uint2(face*SIDE+xy.x,atlas*SIDE+xy.y),make_uint4(hit.id,hit.instance,as<U>(hit.distance+offset),0u));
        });
        _capture_sun=gpu.compile<2>([&](Float3 eye,Float3 f,Float3 r,Float3 u,UInt row){
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            auto uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)*(2.f/float(SUN_SIDE))-1.f;
            auto extent=sun_extent(r,u);
            auto origin=eye+r*(uv.x*extent.x)-u*(uv.y*extent.y);
            auto hit=_tracer.trace(origin,f,Float(1e30f),UInt(INVALID),UInt(INVALID),make_uint2(INVALID));
            if(_sun_slots) {
                UInt key=INVALID;
                if_(hit.id!=INVALID,[&]{key=_geometry.sun_atlas.pair_count?_geometry.sun_atlas.encode(hit.id,hit.instance):hit.id*_sun_slots+hit.instance;});
                if(_sun_key_bits)if_(key!=INVALID,[&]{key|=hit.instance<<_sun_key_bits;});
                _sun->write(xy,make_uint4(as<U>(hit.distance),key,0u,0u));
            } else _sun->write(xy,make_uint4(as<U>(hit.distance),hit.instance,hit.id,0u));
        });
        // The classifier has no BVH or exact triangle-query code in its
        // compiled shader. Compact only the pixels that need that code.
        auto subgroup=gpu.query("subgroup_ops");
        char *end=nullptr;
        auto ops=std::strtoul(subgroup.c_str(),&end,0);
        const bool coalesce=end!=subgroup.c_str()&&!*end&&(ops&0xbu)==0xbu;
        _coherent_available=coalesce;
        _shadow_reset=gpu.compile<1>([&]{for(U i=0;i<SHADOW_COUNTERS;++i)_shadow_count->write(i,0u);});
        _shadow_prepare=gpu.compile<1>([&](IndirectDispatchBufferVar args,IndirectDispatchBufferVar sun_args,
            IndirectDispatchBufferVar complex_args,IndirectDispatchBufferVar fallback_args,IndirectDispatchBufferVar legacy_args){
            args.set_dispatch_count(1u);args.set_kernel(0u,make_uint3(64u,1u,1u),make_uint3(max(1u,_emitter_capacity?min(_emitter_capacity,_shadow_count->read(0u)):_shadow_count->read(0u)),1u,1u));
            sun_args.set_dispatch_count(1u);sun_args.set_kernel(0u,make_uint3(64u,1u,1u),make_uint3(max(1u,_shadow_count->read(SIMPLE_COUNT)),1u,1u));
            complex_args.set_dispatch_count(1u);complex_args.set_kernel(0u,make_uint3(64u,1u,1u),make_uint3(max(1u,_shadow_count->read(COMPLEX_COUNT)),1u,1u));
            fallback_args.set_dispatch_count(1u);fallback_args.set_kernel(0u,make_uint3(64u,1u,1u),make_uint3(max(1u,_shadow_count->read(2u)),1u,1u));
            legacy_args.set_dispatch_count(1u);legacy_args.set_kernel(0u,make_uint3(64u,1u,1u),make_uint3(max(1u,_shadow_count->read(3u)),1u,1u));
        });
        if(_sun_capacity){
            // Independent shadow pixels can be reordered without changing
            // visibility, unlike equal-depth raster primitives. Do not
            // enable the extra passes until F8 measures an actual win.
            auto bucket=[&](UInt record){
                UInt root=_sun_records->read(record*SUN_WORDS+4u).x&(bvh::SunAtlas::ROOTS-1u);
                return (root%bvh::SunAtlas::SIDE)/128u+8u*(root/bvh::SunAtlas::SIDE/128u);
            };
            auto reserve_bucket=[&](UInt b){
                UInt slot=0u;
                if(coalesce){
                    if_(warp_active_all_equal(b),[&]{
                        UInt count=warp_active_count_bits(Bool(true)),base=0u;
                        if_(warp_is_first_active_lane(),[&]{base=_sun_sort_counts->atomic(b).fetch_add(count);});
                        slot=warp_read_first_active_lane(base)+warp_prefix_count_bits(Bool(true));
                    }).else_([&]{slot=_sun_sort_counts->atomic(b).fetch_add(1u);});
                }else slot=_sun_sort_counts->atomic(b).fetch_add(1u);
                return slot;
            };
            _sun_sort_reset=gpu.compile<1>([&]{_sun_sort_counts->write(dispatch_id().x,0u);});
            _sun_sort_histogram=gpu.compile<1>([&]{
                set_block_size(64u);
                UInt i=dispatch_id().x;
                UInt count=_shadow_count->read(SIMPLE_COUNT);
                if_((count>=4096u)&(i<count),[&]{(void)reserve_bucket(bucket(_sun_work->read(i)));});
            });
            _sun_sort_prefix=gpu.compile<1>([&]{
                UInt offset=0u;
                if_(_shadow_count->read(SIMPLE_COUNT)>=4096u,[&]{
                    for(auto b:range(SORT_BUCKETS)){
                        _sun_sort_offsets->write(b,offset);offset+=_sun_sort_counts->read(b);_sun_sort_counts->write(b,0u);
                    }
                });
            });
            _sun_sort_scatter=gpu.compile<1>([&]{
                set_block_size(64u);
                UInt i=dispatch_id().x;
                UInt count=_shadow_count->read(SIMPLE_COUNT);
                if_((count>=4096u)&(i<count),[&]{
                    UInt record=_sun_work->read(i),b=bucket(record);
                    _sun_sorted->write(_sun_sort_offsets->read(b)+reserve_bucket(b),record);
                });
            });
            auto correct=[&]<bool Simple>(){
                return gpu.compile<1>([&](ImageFloat output,Float3 sf,Float3 sr,Float3 su,UInt flags){
                    set_block_size(64u);
                    UInt lane=dispatch_id().x;
                    if_(lane<_shadow_count->read(Simple?SIMPLE_COUNT:COMPLEX_COUNT),[&]{
                        UInt record=0u;
                        if constexpr(Simple){
                            if_(((flags&SORT_FLAG)!=0u)&(_shadow_count->read(SIMPLE_COUNT)>=4096u),[&]{record=_sun_sorted->read(lane);})
                                .else_([&]{record=_sun_work->read(lane);});
                        }else record=_sun_work->read(_sun_capacity-1u-lane);
                        UInt at=record*SUN_WORDS;
                        auto a=_sun_records->read(at),b=_sun_records->read(at+1u),q=_sun_records->read(at+4u);
                        auto origin=make_float3(as<float>(a.x),as<float>(a.y),as<float>(a.z));
                        auto grid=make_float2(as<float>(q.z),as<float>(q.w));
                        UInt result=4u;
                        if constexpr(Simple){
                            auto entry=_geometry.sun_atlas.entry(q.x);
                            result=_tracer.sun_cell_simple(origin,a.w,b.z,as<float>(b.x),as<float>(b.y),entry,q.x,as<float>(q.y),grid);
                        }else result=_tracer.sun_cell<true>(origin,a.w,b.z,as<float>(b.x),as<float>(b.y),q.x,as<float>(q.y),grid);
                        if_(result>=2u,[&]{
                            UInt slot=reserve_shadow(2u,coalesce);_sun_fallback_indices->write(slot,record);
                            if_(result==2u,[&]{(void)reserve_shadow(4u,coalesce);});
                            if_(result==3u,[&]{(void)reserve_shadow(5u,coalesce);});
                            if_(result==4u,[&]{(void)reserve_shadow(6u,coalesce);});
                        }).else_([&]{publish_sun(output,record,b.w,result);});
                    });
                });
            };
            _sun_correct=correct.template operator()<true>();
            _sun_complex=correct.template operator()<false>();
            _sun_fallback=gpu.compile<1>([&](ImageFloat output,Float3 sf,Float3 sr,Float3 su,UInt flags){
                set_block_size(64u);
                UInt lane=dispatch_id().x;
                if_(lane<_shadow_count->read(2u),[&]{
                    UInt record=_sun_fallback_indices->read(lane);
                    auto a=_sun_records->read(record*SUN_WORDS),b=_sun_records->read(record*SUN_WORDS+1u);
                    auto origin=make_float3(as<float>(a.x),as<float>(a.y),as<float>(a.z));
                    Lighting light{make_float3(0.f),sf,sr,su,flags,0u,0u,Bool(false)};
                    auto hit=_tracer.trace<true>(origin,-sf,Float(1e30f),a.w,b.z,sun_hint(origin,light),nullptr,Bool(false),as<float>(b.x),as<float>(b.y));
                    publish_sun(output,record,b.w,ite(hit.id==INVALID,1u,0u));
                });
            });
        }
        auto compile_direct=[&]{return gpu.compile<2>([&](ImageFloat output,Float3 eye,Float3 f,Float3 r,Float3 u,
            Float3 sun,Float3 sf,Float3 sr,Float3 su,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            auto xy=dispatch_id().xy();
            // With no diffuse source there is no reason to reconstruct
            // a surface just to read the authored material emission.
            if_(((flags&1u)==0u)&(lights==0u),[&]{
                auto q=_decoder.visibility(xy);
                UInt id=q.x,instance=q.z;
                Float z=as<float>(q.y);
                Float3 rgb=make_float3(0.f);
                if_((id!=INVALID)&(id/bvh::LANES<_decoder.buffers.cluster_capacity)&
                    (instance!=INVALID)&(instance<U(_decoder.colors.size()))&
                    bvh::finite(z)&(z>0.f)&(z<1e29f),[&]{
                    auto meta=_decoder.info->read(id/bvh::LANES);
                    if_(id%bvh::LANES<meta.x,[&]{rgb=_materials.material(meta.w).xyz();});
                });
                output.write(xy,cubemap::display_color(rgb));
            }).else_([&]{
                ShadowWork work;
                shade<false,false,ShadowQuality::Classify>(output,xy,eye,f,r,u,Float(0.f),lighting,
                    [](const bvh::Surface &,Float3,Float){return make_float3(0.f);},&work);
                enqueue_shadow(xy,work,flags,coalesce);
            });
        });};
        _decoder.coherent_primary=false;_direct=compile_direct();
        if(_coherent_available){_decoder.coherent_primary=true;_direct_coherent=compile_direct();_decoder.coherent_primary=false;}
        _shadow_correct=gpu.compile<1>([&](ImageFloat output,ImageUInt samples,Float3 eye,Float3 f,Float3 r,Float3 u,
            Float3 sun,Float3 sf,Float3 sr,Float3 su,Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(64u);
            UInt lane=dispatch_id().x;
            if_(lane<(_emitter_capacity?min(_emitter_capacity,_shadow_count->read(0u)):_shadow_count->read(0u)),[&]{
                auto queued=_shadow_pixels->read(lane);UInt pixel=queued.x,cached=INVALID;
                if(_sun_capacity)if_(queued.y!=INVALID,[&]{cached=_sun_results->read(queued.y);});
                auto xy=make_uint2(pixel%_decoder.buffers.width,pixel/_decoder.buffers.width);
                if(_emitter_capacity){
                    UInt at=lane*EMITTER_WORDS;
                    auto f4=[&](U i){auto v=_emitter_records->read(at+i);return make_float4(as<float>(v.x),as<float>(v.y),as<float>(v.z),as<float>(v.w));};
                    auto a=_emitter_records->read(at),meta=_emitter_records->read(at+2u);
                    auto origin=make_float3(as<float>(a.x),as<float>(a.y),as<float>(a.z));
                    auto geometry=f4(1u),factors=f4(8u);
                    auto ids=_emitter_records->read(at+9u),slots=_emitter_records->read(at+10u);
                    Float3 incoming=f4(3u).xyz();
                    if_(cached!=INVALID,[&]{incoming=f4(4u).xyz()*cast<float>(cached);});
                    ArrayVar<Float3,4> positions,flux;
                    for(U k=0u;k<_geometry.light_count;++k){
                        positions[k]=bvh::constant(_geometry.lights[k].position);flux[k]=bvh::constant(_geometry.lights[k].flux);
                    }
                    Float eps=max(.25f*_bias,2e-6f*max(abs(origin.x),max(abs(origin.y),abs(origin.z))));
                    for(auto k:dynamic_range(min(lights,_geometry.light_count))){
                        Float factor=factors[k];
                        if_((meta.y&(1u<<k))!=0u,[&]{
                            auto delta=origin-positions[k];Float distance=length(delta);
                            auto direction=-delta/max(distance,1e-8f);
                            Float self=eps+geometry.w/max(dot(geometry.xyz(),direction),.001f);
                            auto hit=_tracer.trace<true>(origin,direction,max(distance-eps,0.f),a.w,meta.x,
                                make_uint2(ids[k],slots[k]),nullptr,Bool(false),eps,self);
                            if_(hit.id!=INVALID,[&]{factor=0.f;});
                        });
                        incoming+=flux[k]*factor;
                    }
                    Float3 direct=make_float3(0.f);
                    if_((incoming.x>0.f)|(incoming.y>0.f)|(incoming.z>0.f),[&]{direct=cubemap::safe_rgb(f4(5u).xyz()*incoming);});
                    Float fresnel=as<float>(meta.z);
                    auto rgb=f4(6u).xyz()+direct*(1.f-fresnel)+f4(7u).xyz()*fresnel;
                    output.write(xy,cubemap::display_color(rgb));
                }else {
                    Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
                    shade<true,true,ShadowQuality::Emitter>(output,xy,eye,f,r,u,mirror,lighting,
                        [&](const bvh::Surface &s,Float3,Float depth){return preview_reflection(samples,xy,s,depth);},nullptr,cached);
                }
            });
        });
        _legacy_correct=gpu.compile<1>([&](ImageFloat output,ImageUInt samples,Float3 eye,Float3 f,Float3 r,Float3 u,
            Float3 sun,Float3 sf,Float3 sr,Float3 su,Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(64u);
            UInt lane=dispatch_id().x;
            if_(lane<_shadow_count->read(3u),[&]{
                UInt pixel=_legacy_pixels->read(lane);
                auto xy=make_uint2(pixel%_decoder.buffers.width,pixel/_decoder.buffers.width);
                Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
                shade<true,true,ShadowQuality::Hybrid>(output,xy,eye,f,r,u,mirror,lighting,
                    [&](const bvh::Surface &s,Float3,Float depth){return preview_reflection(samples,xy,s,depth);});
            });
        });
        _trace_exact=gpu.compile<2>([&](ImageFloat output,
            Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sf,Float3 sr,Float3 su,
            Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            auto xy=dispatch_id().xy();
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            shade<true,false,ShadowQuality::Exact>(output,xy,eye,f,r,u,mirror,lighting,[&](const bvh::Surface &s,Float3 ray,Float){
                bvh::Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
                // The probe remains an intersection hint, never a color sample.
                // There is no screen-space preview to read from anymore.
                return reflection(s,ray,lighting,make_uint2(INVALID),hit);
            });
        });
        if(_wavefront){
            _decoder.coherent_primary=_coherent_available;
            _decoder.coherent_packet=coalesce&&(ops&4u)!=0u;
            _primary_exact=gpu.compile<2>([&](ImageFloat output,
                Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sf,Float3 sr,Float3 su,Float3 upper,
                Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
                set_block_size(8u,8u);
                auto xy=dispatch_id().xy();UInt at=xy.y*_decoder.buffers.width+xy.x;
                Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
                Float3 base=make_float3(0.f);Float weight=0.f;
                _decoder.primary<false,true>(xy,eye,f,r,u,_materials.data,_materials.count,lighting.model,
                    ((flags&1u)!=0u)|(lights!=0u)|(mirror>0.f),[&](const bvh::Surface &s,Float3 ray,Float){
                        Float3 direct=make_float3(0.f);
                        if_(mirror!=1.f,[&]{direct=diffuse<ShadowQuality::Exact>(s,lighting);});
                        if_(mirror>0.f,[&]{weight=fresnel_weight(s,ray,mirror);});
                        base=s.material_data.xyz()+direct*(1.f-weight);
                        if_(same_display_bytes(base,base+upper*weight),[&]{weight=0.f;});
                    });
                _linear->write(at,make_uint4(as<U>(base.x),as<U>(base.y),as<U>(base.z),as<U>(weight)));
                output.write(xy,cubemap::display_color(base));
            });
            _seed_reflections=gpu.compile<2>([&](ImageUInt previous,ImageUInt current,ImageUInt planar,
                Float3 eye,Float3 f,Float3 r,Float3 u,UInt faces,UInt model,UInt valid,UInt planar_valid){
                set_block_size(8u,8u);
                auto cell=dispatch_id().xy();auto xy=min(cell*STEP+STEP/2u,make_uint2(_decoder.buffers.width-1u,_decoder.buffers.height-1u));
                UInt4 out=make_uint4(INVALID);
                if_(as<float>(_linear->read(xy.y*_decoder.buffers.width+xy.x).w)>0.f,[&]{
                    _decoder.primary<false,true>(xy,eye,f,r,u,_materials.data,_materials.count,model!=0u,Bool(true),[&](const bvh::Surface &s,Float3 ray,Float){
                        UInt2 candidate=make_uint2(INVALID);
                        if_(valid!=0u,[&]{auto old=previous.read(cell);if_(old.y!=old.w,[&]{candidate=old.xy();});});
                        if(_planar)if_((candidate.x==INVALID)&(planar_valid!=0u)&(abs(s.normal.y)>.9999f)&(abs(s.geometric.y)>.9999f)&
                            (abs(s.position.y-(_geometry.planar_lo.y+_geometry.planar_hi.y)*.5f)<max(_bias,(_geometry.planar_hi.y-_geometry.planar_lo.y)*.5f)),[&]{
                            auto p=planar.read(xy);UInt id=p.x;
                            if_((id!=INVALID)&(id/bvh::LANES<_decoder.buffers.cluster_capacity)&(p.z!=s.instance),[&]{
                                if_(_tracer.reflection_member(id,p.z),[&]{candidate=make_uint2(id,p.z);});
                            });
                        });
                        auto hit=reflected_hit(s,ray,faces,candidate);
                        out=make_uint4(hit.id,hit.instance,as<U>(hit.distance),s.instance);
                    });
                });
                current.write(cell,out);
            });
            _finish_reflections=gpu.compile<2>([&](ImageFloat output,ImageUInt seeds,
                Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sf,Float3 sr,Float3 su,
                UInt flags,UInt faces,UInt lights,UInt model){
                set_block_size(8u,8u);
                auto xy=dispatch_id().xy();auto word=_linear->read(xy.y*_decoder.buffers.width+xy.x);
                Float weight=as<float>(word.w);
                if_(weight>0.f,[&]{
                    Float3 base=make_float3(as<float>(word.x),as<float>(word.y),as<float>(word.z));
                    Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
                    _decoder.primary<false,true>(xy,eye,f,r,u,_materials.data,_materials.count,lighting.model,Bool(true),[&](const bvh::Surface &s,Float3 ray,Float){
                        auto cell=xy/STEP;auto seed=seeds.read(cell);auto center=min(cell*STEP+STEP/2u,make_uint2(_decoder.buffers.width-1u,_decoder.buffers.height-1u));
                        bvh::Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
                        if_(all(xy==center),[&]{hit.id=seed.x;hit.instance=seed.y;hit.distance=as<float>(seed.z);})
                            .else_([&]{
                                // Only share hits from the other-instance cut;
                                // the receiver's own BLAS always uses full detail.
                                UInt2 candidate=ite(seed.y!=seed.w,seed.xy(),make_uint2(INVALID));
                                hit=reflected_hit(s,ray,faces,candidate);
                            });
                        if_(hit.id!=INVALID,[&]{
                            auto direction=reflected_direction(s,ray);
                            _decoder.surface(hit.id,hit.instance,reflection_origin(s)+direction*hit.distance,direction,
                                _materials.data,_materials.count,lighting.model,((flags&1u)!=0u)|(lights!=0u),[&](const bvh::Surface &secondary){
                                    output.write(xy,cubemap::display_color(base+secondary_radiance(secondary,lighting,base,weight)*weight));
                                });
                        });
                    });
                });
            });
            _decoder.coherent_primary=false;_decoder.coherent_packet=false;
        }
    }

    void sun_basis()
    {
        float a=settings.sun_azimuth*cubemap::PI/180.f,e=settings.sun_elevation*cubemap::PI/180.f;
        _sun_f=bvh::f3(-std::cos(e)*std::cos(a),-std::sin(e),-std::cos(e)*std::sin(a));
        _sun_r=bvh::f3(-std::sin(a),0.f,std::cos(a));
        _sun_u=bvh::cross_cpu(_sun_f,_sun_r);
    }

    bool bake(luisa::compute::Stream &stream)
    {
        // Submit at most one bounded offscreen tile per idle frame. No
        // second Nanite renderer, visibility history or geometry upload.
        if (settings.sun_enabled && settings.sun_strength>0.f && _sun_rows<SUN_SIDE)
        {
            U rows=std::min(4u,SUN_SIDE-_sun_rows);
            stream<<_capture_sun(_probe-_sun_f*(2.f*_radius),_sun_f,_sun_r,_sun_u,_sun_rows)
                .dispatch(luisa::make_uint2(SUN_SIDE,rows));
            _sun_rows+=rows;
            return true;
        }
        bool reflect=settings.reflectivity>0.f && _faces<6u;
        if (reflect || _light_faces<_geometry.light_count*6u)
        {
            U atlas=reflect?0u:1u+_light_faces/6u;
            U face=reflect?_faces:_light_faces%6u;
            if (_cube_atlas!=atlas) {_cube_row=0u;_cube_atlas=atlas;}
            auto p=reflect?_probe:_geometry.lights[atlas-1u].position;
            U rows=std::min(8u,SIDE-_cube_row);
            stream<<_capture(p,cubemap::face_axis(face,0u),cubemap::face_axis(face,1u),cubemap::face_axis(face,2u),atlas,face,_cube_row)
                .dispatch(luisa::make_uint2(SIDE,rows));
            _cube_row+=rows;
            if (_cube_row==SIDE)
            {
                _cube_row=0u;
                if (reflect)++_faces;
                else ++_light_faces;
            }
            return true;
        }
        return false;
    }

public:
    cubemap::Settings settings;

    Cubemap(luisa::compute::Device &gpu,luisa::compute::Stream &stream,nanite_renderer *renderer,
        const std::vector<scene::Material> &materials)
        : _decoder(renderer),_geometry(gpu,stream,renderer,materials),_materials(gpu,stream,materials),
          _tracer{_decoder,_geometry},_renderer(renderer)
    {
        using namespace luisa::compute;
        auto size=luisa::make_uint2(_decoder.buffers.width,_decoder.buffers.height);
        auto grid=luisa::make_uint2((size.x+STEP-1u)/STEP,(size.y+STEP-1u)/STEP);
        _decoder.prepare_transforms(gpu,stream);
        _decoder.prepare_cache(gpu,stream,renderer);
        _decoder.prepare_descriptors(gpu,stream,renderer);
        if(_geometry.shadow_cached&&!_decoder.use_decoded){
            _decoder.primary_offsets=&_geometry.shadow_offsets;
            _decoder.primary_positions=&_geometry.shadow_positions;
        }
        // Display-ready output, with the original tonemap applied in shade().
        _image=gpu.create_image<float>(PixelStorage::BYTE4,size);
        _preview_color=gpu.create_image<float>(PixelStorage::FLOAT4,grid);
        _preview=gpu.create_image<U>(PixelStorage::INT4,grid);
        _shadow_pixels=gpu.create_buffer<luisa::uint2>(size_t(size.x)*size.y);
        _legacy_pixels=gpu.create_buffer<U>(size_t(size.x)*size.y);
        _shadow_count=gpu.create_buffer<U>(SHADOW_COUNTERS);
        _shadow_args=gpu.create_indirect_dispatch_buffer(1u);
        _sun_args=gpu.create_indirect_dispatch_buffer(1u);
        _sun_complex_args=gpu.create_indirect_dispatch_buffer(1u);
        _sun_fallback_args=gpu.create_indirect_dispatch_buffer(1u);
        _legacy_args=gpu.create_indirect_dispatch_buffer(1u);
        if(_geometry.sun_atlas.enabled()) {
            _sun_capacity=U(std::min<size_t>(196608u,size_t(size.x)*size.y));
            _sun_records=gpu.create_buffer<luisa::uint4>(size_t(_sun_capacity)*SUN_WORDS);
            _sun_work=gpu.create_buffer<U>(_sun_capacity);
            _sun_sorted=gpu.create_buffer<U>(_sun_capacity);
            _sun_sort_counts=gpu.create_buffer<U>(SORT_BUCKETS);
            _sun_sort_offsets=gpu.create_buffer<U>(SORT_BUCKETS);
            _sun_fallback_indices=gpu.create_buffer<U>(_sun_capacity);_sun_results=gpu.create_buffer<U>(_sun_capacity);
        }
        _cube=gpu.create_image<U>(PixelStorage::INT4,luisa::make_uint2(6u*SIDE,(1u+_geometry.light_count)*SIDE));
        // Preserve the two-word shadow map whenever the triangle/instance
        // pair fits. Large scenes use the lossless wide representation.
        uint64_t slots=_decoder.transforms.size()/3u;
        uint64_t ids=uint64_t(_decoder.buffers.cluster_capacity)*bvh::LANES;
        if(_geometry.sun_atlas.pair_count||(slots&&slots<=INVALID&&ids<=uint64_t(INVALID)/slots))_sun_slots=U(slots);
        if(_geometry.sun_atlas.pair_count&&slots){
            uint64_t keys=uint64_t(_geometry.sun_atlas.pair_count)*bvh::LANES;
            U bits=U(std::bit_width(keys-1u));
            // Reserve INVALID and avoid a 32-bit shift.
            if(bits>0u&&bits<32u&&((slots-1u)<<bits)+(keys-1u)<INVALID){
                _sun_key_bits=bits;_sun_key_mask=(1u<<bits)-1u;
            }
        }
        _sun=gpu.create_image<U>(_sun_slots?PixelStorage::INT2:PixelStorage::INT4,luisa::make_uint2(SUN_SIDE));
        _sun_constants=gpu.create_buffer<luisa::float4>(1u);
        if(_geometry.light_count){
            uint64_t limit=nanite_detail::basic_gpu_resident_budget_bytes();
            uint64_t used=renderer->generation->bindings->vis.inventory.total;
            uint64_t spare=limit?(limit>used?limit-used:0u):256u*1048576u;
            size_t budget=_geometry.sun_atlas.pair_count?22u*1048576u:size_t(std::min<uint64_t>(12u*1048576u,spare/16u));
            _emitter_capacity=U(std::min<size_t>(size_t(size.x)*size.y,budget/(EMITTER_WORDS*sizeof(luisa::uint4))));
            if(_emitter_capacity)_emitter_records=gpu.create_buffer<luisa::uint4>(size_t(_emitter_capacity)*EMITTER_WORDS);
            if(_geometry.sun_atlas.pair_count){
                _face_directions=gpu.create_buffer<luisa::float4>(6u*SIDE*SIDE);
                auto directions=gpu.compile<1>([&]{
                    UInt i=dispatch_id().x,face=i/(SIDE*SIDE),texel=i%(SIDE*SIDE);
                    auto uv=(make_float2(cast<float>(texel%SIDE),cast<float>(texel/SIDE))+.5f)*(2.f/float(SIDE))-1.f;
                    _face_directions->write(i,make_float4(face_direction(face,uv),0.f));
                });
                stream<<directions().dispatch(6u*SIDE*SIDE)<<synchronize();
                _cached_face_directions=true;
            }
        }
        // F8 shadow records and the ordinary frame execute serially on one
        // stream. Alias the records rather than allocate a second 14 MiB
        // linear framebuffer at 720p. Small scenes without an atlas use a
        // bounded standalone buffer.
        const size_t pixels=size_t(size.x)*size.y;
        if(_sun_records&&_sun_records.size()>=pixels)_linear=_sun_records;
        else if(_emitter_records&&_emitter_records.size()>=pixels)_linear=_emitter_records;
        else if(pixels<=16u*1048576u/sizeof(luisa::uint4))_linear=gpu.create_buffer<luisa::uint4>(pixels);
        _wavefront=bool(_linear);
        if(_wavefront){
            for(auto &seed:_reflection_seeds)seed=gpu.create_image<U>(PixelStorage::INT4,grid);
            // The mirror view is a conservative candidate accelerator only.
            // It shares immutable Nanite data and is admitted under a fixed
            // auxiliary frame budget rather than duplicating a renderer.
            uint64_t bytes=uint64_t(pixels)*32u;
            uint64_t limit=nanite_detail::basic_gpu_resident_budget_bytes();
            uint64_t used=renderer->generation->bindings->vis.inventory.total;
            if(_geometry.planar_available&&_decoder.buffers.visibility_image&&bytes<=32u*1048576u&&
                (!limit||(used<limit&&limit-used>=bytes+96u*1048576u)))
                _planar=std::make_unique<nanite_detail::BasicFrameTargets>(gpu,stream,size.x,size.y);
        }
        if(slots&&slots<=INVALID&&ids<=uint64_t(INVALID)/slots){
            _hint_slots=U(slots);std::vector<U> empty(BLOCKER_CACHE_SIZE,INVALID);
            _blocker_cache=bvh::upload(gpu,stream,empty);
        }
        _done=gpu.create_event();
        _probe=(_geometry.lo+_geometry.hi)*.5f;
        auto extent=_geometry.hi-_geometry.lo;
        _radius=std::max(.505f*std::sqrt(bvh::dot_cpu(extent,extent)),.1f);
        _bias=std::max(.0001f,_radius*1e-5f);
        shaders(gpu);
    }

    Cubemap(const Cubemap &)=delete;
    Cubemap &operator=(const Cubemap &)=delete;

    const Image &image() const noexcept { return _image; }

    cubemap::Progress progress() const
    {
        return {_faces,_light_faces,_geometry.light_count*6u,_sun_rows,
            _exact_valid?_decoder.buffers.height:0u,_decoder.buffers.height,Clock::now()-_last_motion<std::chrono::milliseconds(160),false};
    }

    void sort_sun(luisa::compute::Stream &stream){
        stream<<_sun_sort_reset().dispatch(SORT_BUCKETS);
        stream<<_sun_sort_histogram().dispatch(_sun_args,0u,1u);
        stream<<_sun_sort_prefix().dispatch(1u);
        stream<<_sun_sort_scatter().dispatch(_sun_args,0u,1u);
    }

    // Diagnostic branch: independent exact-ray and material passes on a
    // frozen visibility image. Queue counters are reset for every timing.
    bool profile_shadows(luisa::compute::Stream &stream,const nanite_camera &camera)
    {
        if(!settings.sun_enabled||settings.sun_strength<=0.f||_sun_rows!=SUN_SIDE||
            _light_faces!=_geometry.light_count*6u||settings.reflectivity>0.f){
            std::fprintf(stderr,"[shadow-profile] Enable Sun, finish all bakes, set Reflectivity to zero, press F8.\n");return false;
        }
        auto size=_image.size();
        auto eye=bvh::f3(camera.position[0],camera.position[1],camera.position[2]);
        auto f=bvh::f3(camera.forward[0],camera.forward[1],camera.forward[2]);
        auto r=bvh::f3(camera.right[0],camera.right[1],camera.right[2])*(camera.tan_half_fov_y*float(size.x)/float(size.y));
        auto u=bvh::f3(camera.up[0],camera.up[1],camera.up[2])*camera.tan_half_fov_y;
        auto sun=bvh::f3(settings.sun_color[0],settings.sun_color[1],settings.sun_color[2])*settings.sun_strength;
        U lights=_light_faces/6u,flags=3u|(lights<<2u)|(_sun_atlas_ready<<8u),model=U(settings.model_materials);
        auto direct=[&](U active,U sources){
            auto &shader=_use_coherent?_direct_coherent:_direct;
            stream<<shader(_image,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,active,_faces,sources,model).dispatch(size);
        };
        auto classify=[&](U active){stream<<_shadow_reset().dispatch(1u);direct(active,lights);};
        auto prepare=[&]{stream<<_shadow_prepare(_shadow_args,_sun_args,_sun_complex_args,_sun_fallback_args,_legacy_args).dispatch(1u);};
        auto simple=[&]{if(_sun_capacity&&_sun_atlas_ready)stream<<_sun_correct(_image,_sun_f,_sun_r,_sun_u,flags).dispatch(_sun_args,0u,1u);};
        auto complex=[&]{if(_sun_capacity&&_sun_atlas_ready)stream<<_sun_complex(_image,_sun_f,_sun_r,_sun_u,flags).dispatch(_sun_complex_args,0u,1u);};
        auto local=[&]{simple();complex();};
        auto local_sorted=[&]{
            if(_sun_capacity&&_sun_atlas_ready){
                sort_sun(stream);
                stream<<_sun_correct(_image,_sun_f,_sun_r,_sun_u,flags|SORT_FLAG).dispatch(_sun_args,0u,1u);
                complex();
            }
        };
        auto fallback=[&]{if(_sun_capacity&&_sun_atlas_ready)stream<<_sun_fallback(_image,_sun_f,_sun_r,_sun_u,flags).dispatch(_sun_fallback_args,0u,1u);};
        auto emitters=[&](U active){stream<<_shadow_correct(_image,_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                0.f,active,_faces,lights,model).dispatch(_shadow_args,0u,1u);};
        auto legacy=[&](U active){stream<<_legacy_correct(_image,_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                0.f,active,_faces,lights,model).dispatch(_legacy_args,0u,1u);};
        auto median=[&](auto setup,auto submit){std::array<double,5> samples{};
            stream.synchronize();setup();stream.synchronize();submit();stream.synchronize();
            for(auto &ms:samples){setup();stream.synchronize();auto begin=Clock::now();submit();stream.synchronize();
                ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();}
            std::sort(samples.begin(),samples.end());return samples[2];};
        auto none=[]{};
        _use_coherent=false;
        double scalar_classify=median(none,[&]{classify(flags);});
        double coherent_classify=0.;
        if(_coherent_available){_use_coherent=true;coherent_classify=median(none,[&]{classify(flags);});}
        _use_coherent=coherent_classify>0.&&coherent_classify+std::max(.10,scalar_classify*.025)<scalar_classify;
        double classification=_use_coherent?coherent_classify:scalar_classify;
        double emission=median(none,[&]{direct(0u,0u);});
        double unshadowed=median(none,[&]{direct(1u,0u);});
        classify(flags);stream.synchronize();
        std::array<U,SHADOW_COUNTERS> initial{},final{};
        stream<<_shadow_count.copy_to(initial.data())<<luisa::compute::synchronize();
        auto reset_sun=[&]{stream<<_shadow_count.copy_from(initial.data());prepare();};
        double sunlight=_sun_capacity&&_sun_atlas_ready&&initial[1]?median(reset_sun,local):0.;
        double simple_ms=initial[SIMPLE_COUNT]?median(reset_sun,simple):0.;
        double complex_ms=initial[COMPLEX_COUNT]?median(reset_sun,complex):0.;
        reset_sun();local();prepare();stream.synchronize();stream<<_shadow_count.copy_to(final.data())<<luisa::compute::synchronize();
        double fallback_ms=final[2]?median(none,fallback):0.;
        double emitters_ms=final[0]?median(none,[&]{emitters(flags);}):0.;
        double legacy_ms=final[3]?median(none,[&]{legacy(flags);}):0.;
        U without_sun=(flags&255u)&~1u,bvh_flags=flags&255u;
        double emitter_only=median(none,[&]{classify(without_sun);prepare();emitters(without_sun);legacy(without_sun);});
        double bvh_only=median(none,[&]{classify(bvh_flags);prepare();emitters(bvh_flags);legacy(bvh_flags);});
        classify(flags);prepare();local();prepare();fallback();emitters(flags);legacy(flags);stream.synchronize();
        auto pipeline_run=[&](bool sorted){classify(flags);prepare();if(sorted)local_sorted();else local();prepare();fallback();emitters(flags);legacy(flags);};
        double baseline=median(none,[&]{pipeline_run(false);});
        double sorted_ms=initial[SIMPLE_COUNT]>=4096u?median(none,[&]{pipeline_run(true);}):0.;
        _sun_sort_enabled=sorted_ms>0.&&sorted_ms+std::max(.25,baseline*.04)<baseline;
        double pipeline=_sun_sort_enabled?sorted_ms:baseline;
        // F8 measures the existing shadow classifier, not the displayed
        // unified exact path. Restore the exact image before presentation.
        pipeline_run(_sun_sort_enabled);stream.synchronize();
        render_exact(stream,camera,eye,f,r,u,sun,flags);
        _exact_valid=true;
        const auto &atlas=_geometry.sun_atlas;
        std::fprintf(stderr,"[shadow-profile] %ux%u | emitter sources %u | atlas ready %u | full %u | capped %u | incomplete %u | arena words %u/%u | ref stride %u | dense pairs %u | equation pairs %u | refined %u | grouped %u | incomplete roots %u children %u\n",
            size.x,size.y,lights,_sun_atlas_ready,atlas.full_cells,atlas.capped_cells,atlas.incomplete_cells,atlas.front_refs,atlas.capacity,atlas.stride,atlas.pair_count,atlas.equation_pairs,atlas.refined_cells,atlas.grouped_cells,atlas.root_incomplete,atlas.child_incomplete);
        std::fprintf(stderr,"[shadow-profile] emission %.2f ms | unshadowed sun %.2f ms | classify %.2f ms | local sun %.2f ms | pure sun BVH %.2f ms | emitter correction %.2f ms | legacy %.2f ms\n",
            emission,unshadowed,classification,sunlight,fallback_ms,emitters_ms,legacy_ms);
        std::fprintf(stderr,"[shadow-profile] sun records %u | sun fallback %u (incomplete %u, capped %u, outside %u) | emitter pixels %u | mixed %u | legacy %u | emitter replay capacity %u | emitter-only total %.2f ms | BVH-only total %.2f ms | pipeline total %.2f ms\n",
            std::min(initial[1],_sun_capacity),final[2],final[4],final[5],final[6],final[0],final[7],final[3],_emitter_capacity,emitter_only,bvh_only,pipeline);
        std::fprintf(stderr,"[shadow-local] simple %u / %.2f ms | complex %u / %.2f ms | cached groups %u | depth-indexed cells %u | direct slot bits %u | packed footprints %u\n",
            initial[SIMPLE_COUNT],simple_ms,initial[COMPLEX_COUNT],complex_ms,atlas.equation_groups,atlas.depth_indexed_cells,_sun_key_bits,U(atlas.footprint_refs));
        std::fprintf(stderr,"[shadow-primary] scalar %.2f ms | coherent %.2f ms | selected %s (F8 measured)\n",
            scalar_classify,coherent_classify,_use_coherent?"coherent":"scalar");
        std::fprintf(stderr,"[shadow-sort] unsorted pipeline %.2f ms | spatial pipeline %.2f ms | selected %s (F8 measured; zero = not sampled)\n",
            baseline,sorted_ms,_sun_sort_enabled?"spatial":"unsorted");
        return true;
    }

    F3 reflection_upper(F3 sun) const
    {
        F3 result{};
        for(U c=0u;c<3u;++c){
            double incoming=std::max(0.f,sun[c])/double(cubemap::PI);
            for(U k=0u;k<_geometry.light_count;++k){const auto &l=_geometry.lights[k];
                incoming+=std::max(0.f,l.flux[c])/std::max(double(l.area),double(cubemap::PI)*_bias*_bias);}
            double bound=(incoming*_geometry.max_albedo[c]+_geometry.max_emission[c])*1.001+1e-6;
            result[c]=std::isfinite(bound)?float(std::min(65504.,std::max(0.,bound))):65504.f;
        }
        return result;
    }

    // Mirror the camera in the detected broad floor. The auxiliary target
    // is never presented; projected hits only seed an exact intersection.
    // A stale pose is also safe as a hint, so refresh on spatial changes
    // rather than paying a second geometry pass for every mouse event.
    void planar_view(luisa::compute::Stream &stream,const nanite_camera &camera)
    {
        if(!_planar)return;
        float y=(_geometry.planar_lo.y+_geometry.planar_hi.y)*.5f;
        if(camera.position[1]<=y+camera.near_plane)return;
        float lo=camera.forward[1]-camera.tan_half_fov_y*(std::abs(camera.up[1])+std::abs(camera.right[1])*float(_decoder.buffers.width)/_decoder.buffers.height);
        if(lo>=-.02f)return;
        float alignment=0.f,delta=0.f;
        for(U a=0u;a<3u;++a){alignment+=camera.forward[a]*_planar_camera.forward[a];float d=camera.position[a]-_planar_camera.position[a];delta+=d*d;}
        if(_planar_valid&&alignment>.97f&&delta<_radius*_radius*.0025f)return;
        auto reflected=camera;
        reflected.position[1]=2.f*y-camera.position[1];
        reflected.forward[1]=-camera.forward[1];reflected.right[1]=-camera.right[1];reflected.up[1]=-camera.up[1];
        reflected.debug_render_cells=0u;
        auto &runtime=*_renderer->generation;auto &b=*runtime.bindings;auto &directory=b.basic_bindings;
        if(directory.auxiliary&&directory.auxiliary(directory.data.get(),stream,b.pages,b.vis,_planar_state,reflected,runtime.config.lod_pixels,*_planar)){
            _planar_camera=camera;_planar_valid=true;
        }
    }

    void render_exact(luisa::compute::Stream &stream,const nanite_camera &camera,F3 eye,F3 f,F3 r,F3 u,F3 sun,U flags)
    {
        const auto size=_image.size();U model=U(settings.model_materials);
        if(!_wavefront){
            stream<<_trace_exact(_image,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                settings.reflectivity,flags,_faces,_geometry.light_count,model).dispatch(size);
            return;
        }
        stream<<_primary_exact(_image,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,reflection_upper(sun),
            settings.reflectivity,flags,_faces,_geometry.light_count,model).dispatch(size);
        if(settings.reflectivity<=0.f)return;
        planar_view(stream,camera);
        U next=_seed_index^1u;
        auto &planar=_planar?_planar->target:_preview;
        stream<<_seed_reflections(_reflection_seeds[_seed_index],_reflection_seeds[next],planar,
            eye,f,r,u,_faces,model,U(_seeds_valid),U(_planar_valid)).dispatch(_reflection_seeds[next].size());
        stream<<_finish_reflections(_image,_reflection_seeds[next],eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
            flags,_faces,_geometry.light_count,model).dispatch(size);
        _seed_index=next;_seeds_valid=true;
    }

    bool render(luisa::compute::Stream &stream,const nanite_camera &camera,bool visibility_changed)
    {
        auto now=Clock::now();
        if (visibility_changed || !_previous)_last_motion=now;
        bool dirty=visibility_changed || !_previous || *_previous!=settings;
        if (_azimuth!=settings.sun_azimuth || _elevation!=settings.sun_elevation)
        {
            _azimuth=settings.sun_azimuth;_elevation=settings.sun_elevation;
            sun_basis();_sun_rows=0u;dirty=true;
            stream<<_prepare_sun_constants(_sun_r,_sun_u).dispatch(1u);
            _sun_atlas_ready=0u;_sun_atlas_pending=true;_last_sun_change=now;_sun_sort_enabled=false;
        }
        if (_inflight && _done.is_completed())_inflight=false;
        bool settled=now-_last_motion>=std::chrono::milliseconds(160);
        if(settled&&!_inflight&&_sun_atlas_pending&&settings.sun_enabled&&settings.sun_strength>0.f&&
            now-_last_sun_change>=std::chrono::milliseconds(160)) {
            _sun_atlas_pending=false;
            _sun_atlas_ready=_geometry.sun_atlas.build(stream,_probe,(_geometry.hi-_geometry.lo)*.5f,_sun_f,_sun_r,_sun_u);
            if(_sun_atlas_ready){
                _geometry.refresh_shadow_cache(stream);
                stream<<_prepare_sun_rays(-_sun_f).dispatch(_geometry.sun_atlas.slots);
            }
        }
        const auto size=_image.size();
        auto eye=bvh::f3(camera.position[0],camera.position[1],camera.position[2]);
        auto f=bvh::f3(camera.forward[0],camera.forward[1],camera.forward[2]);
        auto r=bvh::f3(camera.right[0],camera.right[1],camera.right[2])*(camera.tan_half_fov_y*float(size.x)/float(size.y));
        auto u=bvh::f3(camera.up[0],camera.up[1],camera.up[2])*camera.tan_half_fov_y;
        auto color=[](const std::array<float,3> &v){return bvh::f3(v[0],v[1],v[2]);};
        auto sun=color(settings.sun_color)*(settings.sun_enabled?settings.sun_strength:0.f);
        // Baking only supplies acceleration hints. It cannot change the
        // shading model and need not invalidate an unchanged final image.
        // Keep the existing idle bake budget independent of rendering.
        if(settled&&!_inflight&&bake(stream)) {
            stream<<_done.signal();_inflight=true;
        }
        // A bake may have queued the final rows of a face/map. The stream
        // orders those writes before the exact shading dispatch.
        U flags=U(settings.sun_enabled && settings.sun_strength>0.f)|
            (_sun_rows==SUN_SIDE?2u:0u)|((_light_faces/6u)<<2u)|(_sun_atlas_ready<<8u);
        _previous=settings;
        if(!dirty&&_exact_valid)return false;

        // Every changed view uses the same full-resolution shading pass.
        // No motion-dependent quality switch, strip refinement or publish.
        render_exact(stream,camera,eye,f,r,u,sun,flags);
        _exact_valid=true;
        return true;
    }
};
