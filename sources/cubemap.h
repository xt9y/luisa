#pragma once

#include "sources/model.h"
#include <luisa/runtime/event.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "third-party/LuisaCompute/src/ext/stb/stb/stb_image.h"
#undef STB_IMAGE_IMPLEMENTATION
#undef STB_IMAGE_STATIC

namespace cubemap
{
    using namespace luisa::compute;
    using U = uint32_t;
    using F3 = luisa::float3;
    using F4 = luisa::float4;
    using I4 = luisa::uint4;
    using Image = luisa::compute::Image<float>;
    using HitImage = luisa::compute::Image<U>;

    static constexpr U INVALID = NANITE_INVALID_ID;
    static constexpr U LANES = NANITE_CLUSTER_TRIANGLES;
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

    static F3 xyz(F4 v) { return luisa::make_float3(v.x, v.y, v.z); }
    static F3 f3(float x, float y, float z) { return luisa::make_float3(x, y, z); }
    static float dot_cpu(F3 a, F3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
    static F3 cross_cpu(F3 a, F3 b)
    {
        return f3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
    }

    static F3 point(const nanite_detail::Scene &scene, U instance, F3 p)
    {
        auto a = scene.instance_transform(instance, 0u);
        auto b = scene.instance_transform(instance, 1u);
        auto c = scene.instance_transform(instance, 2u);
        return f3(dot_cpu(xyz(a), p)+a.w, dot_cpu(xyz(b), p)+b.w, dot_cpu(xyz(c), p)+c.w);
    }

    template<typename T>
    static Buffer<T> upload(Device &gpu, Stream &stream, std::vector<T> &data)
    {
        if (data.empty()) data.resize(1u);
        auto buffer = gpu.create_buffer<T>(data.size());
        stream << buffer.copy_from(data.data()) << synchronize();
        return buffer;
    }

    static Float3 constant(F3 p) { return make_float3(p.x, p.y, p.z); }

    static Float3 safe_normal(Float3 n, Float3 fallback)
    {
        Float l = dot(n, n);
        return ite(l > 1e-20f, n / sqrt(max(l, 1e-20f)), fallback);
    }

    static Bool finite(Float x) { return (as<U>(x) & 0x7f800000u) != 0x7f800000u; }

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


    // Every triangle is addressed by Nanite's own cluster/triangle ID and
    // the actual physical instance slot. The decoder owns no geometry.
    struct Transform
    {
        Float4 a, b, c;
        Float3 x, y, z;
        Float det;

        Float3 vector(Float3 p) const
        {
            return make_float3(dot(a.xyz(),p),dot(b.xyz(),p),dot(c.xyz(),p));
        }

        Float3 world(Float3 p) const
        {
            return vector(p)+make_float3(a.w,b.w,c.w);
        }

        Float3 local_vector(Float3 p,Float inverse_det) const
        {
            return make_float3(dot(x,p),dot(y,p),dot(z,p))*inverse_det;
        }

        Float3 local_point(Float3 p,Float inverse_det) const
        {
            return local_vector(p-make_float3(a.w,b.w,c.w),inverse_det);
        }

        Float3 normal(Float3 n) const
        {
            return (x*n.x+y*n.y+z*n.z)*ite(det < 0.f, -1.f, 1.f);
        }
    };

    struct Cluster { UInt address; Bool raw; };
    struct Vertices { Float3 a, b, c; UInt ia, ib, ic; };
    struct Surface
    {
        Float3 position, normal, geometric;
        Float2 bary_or_uv;
        bool rasterized;
        Cluster cluster;
        UInt3 vertices;
        Float4 material_data;
        UInt id, instance;
        Bool textured;
        Float lod_error;
    };

    struct Decoder
    {
        nanite_buffers buffers;
        const Buffer<U> &ids, &depth, &instances, &table;
        const Buffer<I4> &clusters, &info, &pool;
        const Buffer<F4> &transforms, &colors;
        // A bounded immutable local-attribute cache. No world-space copies
        // or instance expansion; larger scenes keep the packed decoder.
        Buffer<I4> decoded;
        Buffer<float> lod_errors;
        bool use_decoded=false,has_lod_errors=false;

        explicit Decoder(nanite_renderer *renderer)
            : buffers(nanite_get_buffers(renderer)),
              ids(*static_cast<Buffer<U> *>(buffers.id)),
              depth(*static_cast<Buffer<U> *>(buffers.depth)),
              instances(*static_cast<Buffer<U> *>(buffers.instance_id)),
              table(*static_cast<Buffer<U> *>(buffers.page_table)),
              clusters(*static_cast<Buffer<I4> *>(buffers.clusters)),
              info(*static_cast<Buffer<I4> *>(buffers.cluster_info)),
              pool(*static_cast<Buffer<I4> *>(buffers.page_pool)),
              transforms(*static_cast<Buffer<F4> *>(buffers.transforms)),
              colors(*static_cast<Buffer<F4> *>(buffers.colors))
        {}

        UInt4 visibility(UInt2 xy) const
        {
            if(buffers.visibility_image)
                return (*static_cast<HitImage *>(buffers.visibility_image))->read(xy);
            UInt pixel=xy.y*buffers.width+xy.x;
            return make_uint4(ids->read(pixel),depth->read(pixel),instances->read(pixel),0u);
        }

        UInt word(UInt i) const
        {
            UInt4 v = pool->read(i/4u);
            UInt component = i%4u;
            return ite(component==0u,v.x,ite(component==1u,v.y,ite(component==2u,v.z,v.w)));
        }

        Cluster cluster(UInt page,UInt local,UInt index) const
        {
            if(use_decoded)return {index*NANITE_WORDS_PER_CLUSTER,Bool(true)};
            if (buffers.packed_pages)
            {
                UInt address = page*4u+word(page*4u+1u+local);
                return {address, word(address)==0u};
            }
            return {(page+local)*NANITE_WORDS_PER_CLUSTER, Bool(true)};
        }

        UInt channel(const Cluster &c, U k, UInt i) const
        {
            if(use_decoded)
                return decoded->read(c.address+(k/4u)*LANES+i)[k%4u];
            if (!buffers.packed_pages)
                return pool->read(c.address+(k/4u)*LANES+i)[k%4u];

            UInt result = 0u;
            if_(c.raw, [&] {
                result = word(c.address+1u+(k/4u*LANES+i)*4u+k%4u);
            }).else_([&] {
                auto header = raw_position(c.address+1u+k*3u);
                UInt base = header.x, bits = header.y;
                result = base;
                if_(bits != 0u, [&] {
                    UInt bit = i*bits, address = c.address+header.z+bit/32u;
                    UInt shift = bit%32u, value = word(address)>>shift;
                    if_(shift+bits > 32u, [&] { value = value|(word(address+1u)<<(32u-shift)); });
                    if_(bits < 32u, [&] { value = value&((1u<<bits)-1u); });
                    result = base+value;
                });
            });
            return result;
        }

        // The three vertices share the compressed channel descriptor.
        UInt3 channel3(const Cluster &c, U k, UInt a, UInt b, UInt d) const
        {
            if (use_decoded||!buffers.packed_pages)
                return make_uint3(channel(c,k,a),channel(c,k,b),channel(c,k,d));
            UInt3 result=make_uint3(0u);
            if_(c.raw,[&]{
                UInt start=c.address+1u+(k/4u*LANES)*4u+k%4u;
                result=make_uint3(word(start+a*4u),word(start+b*4u),word(start+d*4u));
            }).else_([&]{
                auto header=raw_position(c.address+1u+k*3u);
                UInt base=header.x,bits=header.y;
                result=make_uint3(base);
                if_(bits!=0u,[&]{
                    UInt payload=c.address+header.z;
                    auto decode=[&](UInt i){
                        UInt bit=i*bits,address=payload+bit/32u,shift=bit%32u;
                        UInt value=word(address)>>shift;
                        if_(shift+bits>32u,[&]{value=value|(word(address+1u)<<(32u-shift));});
                        if_(bits<32u,[&]{value=value&((1u<<bits)-1u);});
                        return base+value;
                    };
                    result=make_uint3(decode(a),decode(b),decode(d));
                });
            });
            return result;
        }

        struct PositionChannels { UInt4 base,bits,payload; };

        PositionChannels position_channels(const Cluster &c) const
        {
            PositionChannels p{make_uint4(0u),make_uint4(0u),make_uint4(0u)};
            if(!use_decoded&&buffers.packed_pages)if_(!c.raw,[&]{
                for(U k=0u;k<4u;++k) {
                    auto h=raw_position(c.address+1u+k*3u);
                    p.base[k]=h.x;p.bits[k]=h.y;p.payload[k]=c.address+h.z;
                }
            });
            return p;
        }

        UInt packed_value(const PositionChannels &p,U k,UInt i) const
        {
            UInt base=p.base[k],bits=p.bits[k],result=base;
            if_(bits!=0u,[&]{
                UInt bit=i*bits,address=p.payload[k]+bit/32u,shift=bit%32u;
                UInt value=word(address)>>shift;
                if_(shift+bits>32u,[&]{value=value|(word(address+1u)<<(32u-shift));});
                if_(bits<32u,[&]{value=value&((1u<<bits)-1u);});
                result=base+value;
            });
            return result;
        }

        UInt3 raw_position(UInt address) const
        {
            UInt4 a=pool->read(address/4u);
            UInt shift=address%4u;
            UInt3 result=a.xyz();
            if_(shift==1u,[&]{result=make_uint3(a.y,a.z,a.w);}).else_([&]{
                if_(shift>1u,[&]{
                    UInt4 b=pool->read(address/4u+1u);
                    result=ite(shift==2u,make_uint3(a.z,a.w,b.x),make_uint3(a.w,b.x,b.y));
                });
            });
            return result;
        }

        Vertices vertices(const Cluster &c,UInt triangle,const PositionChannels &p) const
        {
            UInt ia=0u,ib=0u,ic=0u;
            UInt3 a=make_uint3(0u),b=make_uint3(0u),d=make_uint3(0u);
            auto indices=[&](UInt bits){ia=bits&255u;ib=(bits>>8u)&255u;ic=(bits>>16u)&255u;};
            if(use_decoded) {
                indices(decoded->read(c.address+triangle).w);
                a=decoded->read(c.address+ia).xyz();b=decoded->read(c.address+ib).xyz();d=decoded->read(c.address+ic).xyz();
            }else if(!buffers.packed_pages) {
                indices(pool->read(c.address+triangle).w);
                a=pool->read(c.address+ia).xyz();b=pool->read(c.address+ib).xyz();d=pool->read(c.address+ic).xyz();
            }else{
                if_(c.raw,[&]{
                    UInt start=c.address+1u;
                    indices(word(start+triangle*4u+3u));
                    a=raw_position(start+ia*4u);b=raw_position(start+ib*4u);d=raw_position(start+ic*4u);
                }).else_([&]{
                    indices(packed_value(p,3u,triangle));
                    auto pos=[&](UInt i){return make_uint3(packed_value(p,0u,i),packed_value(p,1u,i),packed_value(p,2u,i));};
                    a=pos(ia);b=pos(ib);d=pos(ic);
                });
            }
            return {make_float3(as<float>(a.x),as<float>(a.y),as<float>(a.z)),
                make_float3(as<float>(b.x),as<float>(b.y),as<float>(b.z)),
                make_float3(as<float>(d.x),as<float>(d.y),as<float>(d.z)),ia,ib,ic};
        }

        Vertices vertices(const Cluster &c,UInt triangle) const
        {
            return vertices(c,triangle,position_channels(c));
        }

        void prepare_cache(Device &gpu,Stream &stream,nanite_renderer *renderer)
        {
            const auto &binding=*renderer->generation->bindings;
            if(!binding.scene->basic_resident_only||!buffers.cluster_capacity)return;
            const auto &scene=*binding.scene;
            uint64_t budget=nanite_detail::basic_gpu_resident_budget_bytes();
            uint64_t spare=budget?(binding.vis.inventory.total<budget?budget-binding.vis.inventory.total:0u):256u*1048576u;
            // Keep the simplifier's actual local-space error for both
            // complete uniform cuts and adaptive DAG cuts. The latter's
            // error belongs to the group replaced by the current part.
            uint64_t error_bytes=uint64_t(buffers.cluster_capacity)*sizeof(float);
            if(error_bytes<=std::min<uint64_t>(8u*1048576u,spare/16u)) {
                std::vector<float> errors(buffers.cluster_capacity,0.f);
                bool nonzero=false;
                for(const auto &d:scene.basic_draws) {
                    float error=d.error;
                    if(d.dag_group!=INVALID)
                        error=d.dag_child!=INVALID&&d.dag_child<scene.basic_dag_groups.size()?
                            scene.basic_dag_groups[d.dag_child].error:0.f;
                    if(!std::isfinite(error)||!(error>0.f))continue;
                    size_t first=d.first_cluster,end=std::min<size_t>(errors.size(),first+d.cluster_count);
                    if(first<end){std::fill(errors.begin()+first,errors.begin()+end,error);nonzero=true;}
                }
                if(nonzero){lod_errors=upload(gpu,stream,errors);has_lod_errors=true;spare-=error_bytes;}
            }
            // Small/medium scenes benefit from avoiding packed channel
            // decoding in every pixel and secondary triangle test. Keep
            // this immutable cache bounded; large scenes stay packed.
            if(!buffers.packed_pages)return;
            uint64_t bytes=uint64_t(buffers.cluster_capacity)*NANITE_WORDS_PER_CLUSTER*sizeof(I4);
            if(bytes>std::min<uint64_t>(32u*1048576u,spare/8u))return;
            decoded=gpu.create_buffer<I4>(size_t(buffers.cluster_capacity)*NANITE_WORDS_PER_CLUSTER);
            auto decode=gpu.compile<1>([&]{
                UInt i=dispatch_id().x,index=i/LANES,lane=i%LANES;
                auto record=clusters->read(index),meta=info->read(index);
                UInt4 pos=make_uint4(0u),attr=make_uint4(0u);
                if_((meta.x>0u)&(record.x<buffers.page_count),[&]{
                    UInt page=table->read(record.x);
                    if_(page!=INVALID,[&]{
                        auto c=cluster(page,record.y,index);
                        pos=make_uint4(channel(c,0u,lane),channel(c,1u,lane),channel(c,2u,lane),channel(c,3u,lane));
                        attr=make_uint4(channel(c,4u,lane),channel(c,5u,lane),channel(c,6u,lane),channel(c,7u,lane));
                    });
                });
                UInt address=index*NANITE_WORDS_PER_CLUSTER+lane;
                decoded->write(address,pos);decoded->write(address+LANES,attr);
            });
            stream<<decode().dispatch(buffers.cluster_capacity*LANES)<<synchronize();
            use_decoded=true;
        }

        Transform transform(UInt slot) const
        {
            Float4 a = transforms->read(slot*3u), b = transforms->read(slot*3u+1u), c = transforms->read(slot*3u+2u);
            auto x = make_float3(a.x, b.x, c.x), y = make_float3(a.y, b.y, c.y), z = make_float3(a.z, b.z, c.z);
            return {a, b, c, cross(y, z), cross(z, x), cross(x, y), dot(x, cross(y, z))};
        }

        static Float3 normal(UInt bits)
        {
            auto f = make_float2(cast<float>(bits&65535u), cast<float>(bits>>16u))*(2.f/65535.f)-1.f;
            Float3 n = make_float3(f.x, f.y, 1.f-abs(f.x)-abs(f.y));
            Float fold = max(-n.z, 0.f);
            n.x += ite(n.x>=0.f, -fold, fold);
            n.y += ite(n.y>=0.f, -fold, fold);
            return safe_normal(n,make_float3(0.f,0.f,1.f));
        }

        template<typename F>
        void triangle(UInt id, UInt instance, F fn) const
        {
            UInt index = id/LANES, local = id%LANES;
            if_((id != INVALID)&(index < buffers.cluster_capacity)&(instance < U(colors.size()))&(instance < U(transforms.size()/3u)), [&] {
                auto record = clusters->read(index), metadata = info->read(index);
                if_((record.x < buffers.page_count)&(local < metadata.x), [&] {
                    UInt page = table->read(record.x);
                    if_(page != INVALID, [&] { fn(cluster(page,record.y,index),local,metadata.w); });
                });
            });
        }

        template<bool ReceiverOnly=false,typename F>
        void surface(UInt id,UInt instance,Float3 p,Float3 direction,
            const Buffer<F4> &materials,U material_count,Bool model,Bool need_normal,F fn) const
        {
            triangle(id, instance, [&](const Cluster &c, UInt local, UInt material) {
                auto v = vertices(c, local);
                auto m = transform(instance);
                auto a=m.world(v.a),e1=m.vector(v.b-v.a),e2=m.vector(v.c-v.a);
                auto g = cross(e1, e2);
                Float area = dot(g, g);
                if_(area > 1e-20f, [&] {
                    Float3 gn=g/sqrt(area),n=gn;
                    // Reconstruct against the actual triangle plane, not
                    // the quantized/interpolated raster depth alone.
                    p=p+gn*dot(a-p,gn);
                    Float lod_error=0.f;
                    if constexpr(!ReceiverOnly) if(has_lod_errors) {
                        Float local_error=lod_errors->read(id/LANES);
                        if_(local_error>0.f,[&]{
                            lod_error=local_error*length(m.a.xyz()*gn.x+m.b.xyz()*gn.y+m.c.xyz()*gn.z);
                        });
                    }
                    Float2 bary=make_float2(0.f);
                    Float4 mat=make_float4(0.f,0.f,0.f,-1.f);
                    Bool textured=false;
                    if constexpr(!ReceiverOnly) {
                        if_(material<material_count,[&]{mat=materials->read(material);});
                        textured=model&(mat.w>=0.f);
                    }
                    UInt flags=0u;
                    if_(need_normal|textured,[&]{
                        auto f=channel3(c,7u,v.ia,v.ib,v.ic);
                        flags=f.x&f.y&f.z;
                    });
                    textured=textured&((flags&2u)!=0u);
                    Bool normals=need_normal&((flags&1u)!=0u);
                    if_(normals|textured,[&]{
                        Float inv_area=1.f/area;
                        Float u=clamp(dot(cross(p-a,e2),g)*inv_area,0.f,1.f);
                        Float w=clamp(dot(cross(e1,p-a),g)*inv_area,0.f,1.f-u);
                        bary=make_float2(u,w);
                        if_(normals,[&]{
                            auto bits=channel3(c,4u,v.ia,v.ib,v.ic);
                            auto local_n=normal(bits.x)*(1.f-u-w)+normal(bits.y)*u+normal(bits.z)*w;
                            n=safe_normal(m.normal(local_n),gn);
                            if_(dot(n,gn)<0.f,[&]{n=-n;});
                        });
                    });
                    if_(dot(gn,direction)>0.f,[&]{gn=-gn;n=-n;});
                    fn(Surface{p,n,gn,bary,false,c,make_uint3(v.ia,v.ib,v.ic),mat,id,instance,textured,lod_error});
                });
            });
        }

        template<bool ReceiverOnly=false,typename F>
        void primary(UInt2 xy,Float3 eye,Float3 forward,Float3 right,Float3 up,
            const Buffer<F4> &materials,U material_count,Bool model,Bool need_normal,F fn) const
        {
            auto q=visibility(xy);
            UInt id=q.x,instance=q.z;
            Float z=as<float>(q.y);
            if_((id != INVALID)&(instance != INVALID)&finite(z)&(z>0.f)&(z<1e29f), [&] {
                auto screen = (make_float2(cast<float>(xy.x), cast<float>(xy.y))+.5f)/make_float2(float(buffers.width), float(buffers.height));
                Float3 view_ray = forward+(2.f*screen.x-1.f)*right+(1.f-2.f*screen.y)*up;
                auto d = normalize(view_ray);
                auto p = eye+view_ray*z;
                if(!buffers.surface_attributes) {
                    surface<ReceiverOnly>(id,instance,p,d,materials,material_count,model,need_normal,[&](const Surface &s){fn(s,d,z);});
                    return;
                }
                // Rasterization already interpolated this winning fragment.
                // No page lookup, decompression or per-pixel triangle reconstruction.
                auto attr=(*static_cast<HitImage *>(buffers.surface_attributes))->read(xy);
                auto gn=normal(q.w),n=normal(attr.x);
                Float4 mat=make_float4(0.f,0.f,0.f,-1.f);
                Float error=0.f;
                Float2 uv=make_float2(0.f);
                Bool textured=false;
                if constexpr(!ReceiverOnly) {
                    UInt material=info->read(id/LANES).w;
                    if_(material<material_count,[&]{mat=materials->read(material);});
                    textured=model&(mat.w>=0.f)&(attr.y!=INVALID);
                    uv=make_float2(cast<float>(attr.y&65535u),cast<float>(attr.y>>16u))/65535.f;
                    if(has_lod_errors) {
                        Float local=lod_errors->read(id/LANES);
                        if_(local>0.f,[&]{
                            auto a=transforms->read(instance*3u),b=transforms->read(instance*3u+1u),c=transforms->read(instance*3u+2u);
                            error=local*length(a.xyz()*gn.x+b.xyz()*gn.y+c.xyz()*gn.z);
                        });
                    }
                }
                fn(Surface{p,n,gn,uv,true,{UInt(0u),Bool(false)},make_uint3(0u),mat,id,instance,textured,error},d,z);
            });
        }
    };

    struct Light
    {
        F3 position{}, normal{}, flux{};
        float area = 0.f;
    };

    // Two-level acceleration: one local cluster tree per source mesh, and
    // one instance tree. No expanded world-space triangle/vertex arrays.
    struct Geometry
    {
        struct Item { F3 lo, hi; U value, count, child; };
        static constexpr U TRIANGLES_PER_BOX=8u;
        static constexpr U LEAF_BIT=0x80000000u;
        // Binary SAH nodes are temporary CPU construction data only.
        std::vector<F4> boxes,triangle_boxes,wide_boxes;
        std::vector<I4> nodes,wide_children,wide_leaves;
        std::vector<U> wide_parents;
        Buffer<F4> bounds,triangle_bounds;
        Buffer<I4> metadata,leaves;
        Buffer<U> parents;
        U root = 0u;
        F3 lo, hi;
        std::array<Light, 4> lights{};
        U light_count = 0u;

        static F3 lower(F3 a, F3 b) { return f3(std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)); }
        static F3 upper(F3 a, F3 b) { return f3(std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)); }

        static float area(F3 lo,F3 hi)
        {
            auto d=hi-lo;
            return d.x*d.y+d.y*d.z+d.z*d.x;
        }

        static Item padded(F3 lo,F3 hi,U value,U count,U child)
        {
            float eps=std::max(1e-5f,1e-6f*std::max({std::abs(lo.x),std::abs(lo.y),std::abs(lo.z),
                std::abs(hi.x),std::abs(hi.y),std::abs(hi.z)}));
            auto pad=f3(eps,eps,eps);
            return {lo-pad,hi+pad,value,count,child};
        }

        // Binned SAH over the existing local clusters and world placements.
        // Fall back to a balanced median for coincident or degenerate bounds.
        U build(std::vector<Item> &items,size_t first,size_t end)
        {
            U id=U(nodes.size());
            if(nodes.size()>=INVALID-1u)throw std::runtime_error("Cubemap node capacity exceeded");
            nodes.emplace_back();boxes.resize(boxes.size()+2u);
            auto a=items[first].lo,b=items[first].hi;
            auto ca=(a+b)*.5f,cb=ca;
            for(size_t i=first+1u;i<end;++i) {
                a=lower(a,items[i].lo);b=upper(b,items[i].hi);
                auto c=(items[i].lo+items[i].hi)*.5f;
                ca=lower(ca,c);cb=upper(cb,c);
            }
            boxes[2u*id]=luisa::make_float4(a.x,a.y,a.z,0.f);
            boxes[2u*id+1u]=luisa::make_float4(b.x,b.y,b.z,0.f);
            if(end-first==1u) {
                const auto &v=items[first];
                nodes[id]=luisa::make_uint4(id+1u,v.value,v.count,v.child);
                return id;
            }
            constexpr U BINS=8u;
            struct Bin {
                F3 lo=f3(INFINITY,INFINITY,INFINITY),hi=f3(-INFINITY,-INFINITY,-INFINITY);
                size_t count=0u;
            };
            auto join=[](Bin &a,const Bin &b){
                if(b.count){a.lo=lower(a.lo,b.lo);a.hi=upper(a.hi,b.hi);a.count+=b.count;}
            };
            auto d=cb-ca;
            float best=INFINITY;U best_axis=0u,best_split=0u;
            auto bucket=[&](const Item &v,U axis){
                return std::min(BINS-1u,U(std::clamp(((v.lo[axis]+v.hi[axis])*.5f-ca[axis])/d[axis],0.f,1.f)*float(BINS)));
            };
            // Small ranges are already cheap and balanced.
            if(end-first>4u)for(U axis=0u;axis<3u;++axis) {
                if(!(d[axis]>1e-12f))continue;
                std::array<Bin,BINS> bins{},suffix{};
                for(size_t i=first;i<end;++i) {
                    auto &v=bins[bucket(items[i],axis)];
                    v.lo=lower(v.lo,items[i].lo);v.hi=upper(v.hi,items[i].hi);++v.count;
                }
                Bin right{};
                for(U k=BINS;k-->0u;){join(right,bins[k]);suffix[k]=right;}
                Bin left{};
                for(U k=0u;k+1u<BINS;++k) {
                    join(left,bins[k]);const auto &r=suffix[k+1u];
                    if(!left.count||!r.count)continue;
                    float cost=area(left.lo,left.hi)*float(left.count)+area(r.lo,r.hi)*float(r.count);
                    if(cost<best){best=cost;best_axis=axis;best_split=k;}
                }
            }
            size_t mid=first;
            if(std::isfinite(best))
                mid=size_t(std::partition(items.begin()+first,items.begin()+end,[&](const Item &v){
                    return bucket(v,best_axis)<=best_split;
                })-items.begin());
            // Avoid pathological recursion from very unbalanced SAH splits.
            if(mid<=first+(end-first)/16u||mid>=end-(end-first)/16u) {
                U axis=d.x>=d.y&&d.x>=d.z?0u:d.y>=d.z?1u:2u;
                mid=first+(end-first)/2u;
                std::nth_element(items.begin()+first,items.begin()+mid,items.begin()+end,[axis](const Item &x,const Item &y){
                    return x.lo[axis]+x.hi[axis]<y.lo[axis]+y.hi[axis];
                });
            }
            build(items,first,mid);build(items,mid,end);
            nodes[id]=luisa::make_uint4(U(nodes.size()),0u,0u,0u);
            return id;
        }

        // Collapse the binary SAH tree into ordered frontiers of up to
        // four children. Expand the largest internal bound first, keeping
        // the original depth-first leaf order. BLAS roots are independent.
        U collapse(U binary,U parent,bool top,const std::vector<U> &blas_roots,
            const std::vector<U> &wide_roots)
        {
            if(wide_children.size()>=size_t(INVALID)/6u)
                throw std::runtime_error("Cubemap BVH4 node capacity exceeded");
            U id=U(wide_children.size());
            wide_children.push_back(luisa::make_uint4(INVALID,INVALID,INVALID,INVALID));
            wide_parents.push_back(parent);
            wide_boxes.resize(wide_boxes.size()+6u);
            std::array<U,4> frontier{binary,INVALID,INVALID,INVALID};
            U count=1u;
            while(count<4u) {
                U expand=INVALID;float largest=-1.f;
                for(U k=0u;k<count;++k) {
                    U n=frontier[k];
                    if(nodes[n].z!=0u)continue;
                    float a=area(xyz(boxes[2u*n]),xyz(boxes[2u*n+1u]));
                    if(expand==INVALID||a>largest){expand=k;largest=a;}
                }
                if(expand==INVALID)break;
                U left=frontier[expand]+1u,right=nodes[left].x;
                for(U k=count;k>expand+1u;--k)frontier[k]=frontier[k-1u];
                frontier[expand]=left;frontier[expand+1u]=right;++count;
            }
            std::array<F4,6> child_bounds{};
            I4 refs=luisa::make_uint4(INVALID,INVALID,INVALID,INVALID);
            for(U k=0u;k<count;++k) {
                U n=frontier[k];
                auto a=boxes[2u*n],b=boxes[2u*n+1u];
                for(U axis=0u;axis<3u;++axis) {
                    child_bounds[axis][k]=a[axis];
                    child_bounds[axis+3u][k]=b[axis];
                }
                auto leaf=nodes[n];
                if(leaf.z!=0u) {
                    if(wide_leaves.size()>=LEAF_BIT-1u)
                        throw std::runtime_error("Cubemap BVH4 leaf capacity exceeded");
                    if(top) {
                        auto it=std::lower_bound(blas_roots.begin(),blas_roots.end(),leaf.w);
                        if(it==blas_roots.end()||*it!=leaf.w)
                            throw std::runtime_error("Invalid cubemap BLAS root");
                        leaf.w=wide_roots[size_t(it-blas_roots.begin())];
                        leaf.x=leaf.w; // Default reflection BLAS is the exact BLAS.
                    }
                    refs[k]=LEAF_BIT|U(wide_leaves.size());
                    wide_leaves.push_back(leaf);
                } else refs[k]=collapse(n,id*4u+k,top,blas_roots,wide_roots);
            }
            for(U axis=0u;axis<6u;++axis)wide_boxes[size_t(id)*6u+axis]=child_bounds[axis];
            wide_children[id]=refs;
            return id;
        }

        static Item placement(const nanite_detail::Scene &scene,U logical,U physical,U blas,F3 lo,F3 hi)
        {
            auto center=(lo+hi)*.5f,extent=(hi-lo)*.5f;
            auto p=point(scene,logical,center);
            F3 e=f3(0.f,0.f,0.f);
            for(U axis=0u;axis<3u;++axis) {
                auto row=scene.instance_transform(logical,axis);
                e[axis]=std::abs(row.x)*extent.x+std::abs(row.y)*extent.y+std::abs(row.z)*extent.z;
            }
            // Keep the scale in the temporary leaf's nonzero count field.
            float scale=std::max(scene.instance_scale(logical),1e-20f);
            return padded(p-e,p+e,physical,std::bit_cast<U>(scale),blas);
        }

        Geometry(Device &gpu, Stream &stream, nanite_renderer *renderer, const std::vector<scene::Material> &materials)
        {
            const auto &binding = *renderer->generation->bindings;
            const auto &scene = *binding.scene;
            if (!scene.basic_resident_only)
                throw std::runtime_error("Cubemap requires Nanite's complete resident scene");
            lo = scene.lo; hi = scene.hi;
            std::vector<Item> placements, clusters;
            std::vector<U> blas_roots,wide_roots,source_draws;
            placements.reserve(scene.instance_count());
            U cached_page=INVALID,cached_cluster=INVALID;
            std::vector<U> words;
            std::array<F3,LANES> positions{};
            // Optional bounds are metadata only; cap their memory cost.
            const uint64_t budget=nanite_detail::basic_gpu_resident_budget_bytes();
            const uint64_t spare=budget?(binding.vis.inventory.total<budget?budget-binding.vis.inventory.total:0u):256u*1048576u;
            const size_t max_triangle_words=size_t(std::min<uint64_t>(32u*1048576u,spare/8u)/sizeof(F4));
            std::array<double,4> scores{INFINITY,INFINITY,INFINITY,INFINITY};
            std::array<float,4> luminances{};
            double total = 0.;
            std::mt19937 rng(1u);
            std::uniform_real_distribution<double> random(1e-10,1.);
            auto triangle = [&](U page, U cluster, U t) {
                if (cached_page != page)
                {
                    auto decoded = nanite_detail::decode_geometry_page(scene.pages[page], true);
                    words.resize(decoded.size()*4u);
                    std::memcpy(words.data(), decoded.data(), words.size()*sizeof(U));
                    cached_page=page;cached_cluster=INVALID;
                }
                auto read=[&](U k,U i){return nanite_packed::decode_channel(words,cluster,k,i);};
                if(cached_cluster!=cluster) {
                    for(U i=0u;i<LANES;++i)positions[i]=f3(std::bit_cast<float>(read(0u,i)),
                        std::bit_cast<float>(read(1u,i)),std::bit_cast<float>(read(2u,i)));
                    cached_cluster=cluster;
                }
                U indices=read(3u,t);
                return std::array<F3,3>{positions[indices&127u],positions[(indices>>8u)&127u],positions[(indices>>16u)&127u]};
            };
            // Use identical spatial bounds and triangle-group construction
            // for exact and optional reflection cuts.
            auto collect=[&](const auto &d,size_t word_limit) {
                clusters.clear(); clusters.reserve(d.cluster_count);
                for(U k=0u;k<d.cluster_count;++k) {
                    auto rec=scene.cluster_record(d,k);
                    U count=scene.cluster_information(d,k).x;
                    if(!count)continue;
                    U groups=(count+TRIANGLES_PER_BOX-1u)/TRIANGLES_PER_BOX;
                    bool sub=groups>1u&&triangle_boxes.size()+size_t(groups)*2u<=word_limit;
                    U offset=sub?U(triangle_boxes.size()):INVALID;
                    F3 lo=f3(INFINITY,INFINITY,INFINITY),hi=f3(-INFINITY,-INFINITY,-INFINITY);
                    for(U g=0u;g<groups;++g) {
                        F3 a=f3(INFINITY,INFINITY,INFINITY),b=f3(-INFINITY,-INFINITY,-INFINITY);
                        for(U t=g*TRIANGLES_PER_BOX;t<std::min(count,(g+1u)*TRIANGLES_PER_BOX);++t)
                            for(auto p:triangle(rec.x,rec.y,t)){a=lower(a,p);b=upper(b,p);}
                        lo=lower(lo,a);hi=upper(hi,b);
                        if(sub) {
                            auto bound=padded(a,b,0u,0u,0u);
                            triangle_boxes.push_back(luisa::make_float4(bound.lo.x,bound.lo.y,bound.lo.z,0.f));
                            triangle_boxes.push_back(luisa::make_float4(bound.hi.x,bound.hi.y,bound.hi.z,0.f));
                        }
                    }
                    clusters.push_back(padded(lo,hi,d.first_cluster+k,count,offset));
                }
            };
            for (const auto &d:scene.basic_draws)
            {
                if (d.instances.empty() || d.cluster_level != 0u) continue;
                collect(d,max_triangle_words);
                if(clusters.empty())continue;
                U blas=build(clusters,0u,clusters.size());
                blas_roots.push_back(blas);
                source_draws.push_back(U(&d-scene.basic_draws.data()));
                auto local_lo=xyz(boxes[blas*2u]),local_hi=xyz(boxes[blas*2u+1u]);
                for(U logical:d.instances)
                    placements.push_back(placement(scene,logical,binding.vis.physical_instance_slot(logical),blas,local_lo,local_hi));
                const auto material = d.cluster_material;
                F3 emission=f3(0.f,0.f,0.f);
                if (material<materials.size())
                {
                    const auto &e=materials[material].emission;
                    emission=f3(std::max(0.f,e[0]),std::max(0.f,e[1]),std::max(0.f,e[2]));
                }
                float luminance=dot_cpu(emission,f3(.2126f,.7152f,.0722f));
                 if (luminance<=0.f) continue;
                 for (U k=0u;k<d.cluster_count;++k)
                {
                    auto rec=scene.cluster_record(d,k);
                    U count=scene.cluster_information(d,k).x;
                    if (!count) continue;
                    for (U t=0u;t<count;++t)
                    {
                        auto q=triangle(rec.x,rec.y,t);
                        for (U logical:d.instances)
                        {
                            auto a=point(scene,logical,q[0]),b=point(scene,logical,q[1]),c=point(scene,logical,q[2]);
                            auto n=cross_cpu(b-a,c-a);
                            float length=std::sqrt(dot_cpu(n,n)),area=.5f*length;
                            double weight=double(area)*luminance;
                            if (!(weight>0.) || !std::isfinite(weight)) continue;
                            total+=weight;
                            for (U j=0u;j<4u;++j)
                            {
                                double score=-std::log(random(rng))/weight;
                                if (score<scores[j])
                                {
                                    scores[j]=score; luminances[j]=luminance;
                                    lights[j]={(a+b+c)/3.f,n/length,emission,area};
                                }
                            }
                        }
                    }
                }
            }
            if (placements.empty()) throw std::runtime_error("No resident Nanite source clusters");
            U binary_root=build(placements,0u,placements.size());
            wide_roots.reserve(blas_roots.size());
            for(U blas:blas_roots)
                wide_roots.push_back(collapse(blas,INVALID,false,blas_roots,wide_roots));
            const size_t blas_leaf_count=wide_leaves.size();
            root=collapse(binary_root,INVALID,true,blas_roots,wide_roots);
            const size_t top_leaf_end=wide_leaves.size();
            if (total>0.)
            {
                light_count=4u;
                for (U j=0u;j<4u;++j)
                {
                    float scale=float(total/(4.*luminances[j]));
                    lights[j].flux=lights[j].flux*scale; lights[j].area=scale;
                }
            }
            auto bytes=[&] {
                return uint64_t(wide_boxes.size()+triangle_boxes.size())*sizeof(F4)+
                    uint64_t(wide_children.size()+wide_leaves.size())*sizeof(I4)+
                    uint64_t(wide_parents.size())*sizeof(U);
            };
            if(budget&&binding.vis.inventory.total<=budget&&bytes()>budget-binding.vis.inventory.total&&!triangle_boxes.empty()) {
                // Invalidate both GPU leaves and the temporary CPU leaves
                // used to estimate the cost of the optional reflection cut.
                for(size_t i=0u;i<blas_leaf_count;++i)wide_leaves[i].w=INVALID;
                for(U i=0u;i<binary_root;++i)if(nodes[i].z)nodes[i].w=INVALID;
                std::vector<F4>().swap(triangle_boxes);
            }
            if (budget && (binding.vis.inventory.total>budget ||
                 bytes()>budget-binding.vis.inventory.total))
                throw std::runtime_error("Not enough free memory for Nanite cubemap BVH4 traversal metadata");
            // Add an optional complete simplified cut for reflection rays
            // only. Keep full-detail shadows, emitters and the receiver's
            // own instance exact. No camera-driven rebuilds or vertex copies.
            const uint64_t base_bytes=bytes();
            const uint64_t lod_budget=std::min<uint64_t>(8u*1048576u,
                budget ? (spare>base_bytes?(spare-base_bytes)/2u:0u) : 8u*1048576u);
            std::vector<U> reflection_roots=wide_roots;
            std::vector<float> reflection_errors(wide_roots.size(),0.f);
            auto leaf_cost=[&](U begin) {
                double sum=0.;
                // Weight the actual boxes visited by a ray. A large cluster
                // with small triangle groups need not test every triangle.
                for(U k=begin;k<nodes[begin].x;++k) {
                    const auto &leaf=nodes[k];
                    if(!leaf.z)continue;
                    double a=area(xyz(boxes[2u*k]),xyz(boxes[2u*k+1u]));
                    if(leaf.w==INVALID){sum+=a*leaf.z;continue;}
                    for(U t=0u;t<leaf.z;t+=TRIANGLES_PER_BOX) {
                        U j=leaf.w+2u*(t/TRIANGLES_PER_BOX);
                        sum+=a+double(area(xyz(triangle_boxes[j]),xyz(triangle_boxes[j+1u])))*
                            std::min(TRIANGLES_PER_BOX,leaf.z-t);
                    }
                }
                return sum;
            };
            for(size_t i=0u;i<source_draws.size();++i) {
                if(bytes()-base_bytes>=lod_budget)break;
                U index=source_draws[i],exact=blas_roots[i];
                const auto &source=scene.basic_draws[index];
                if(source.source_draw!=index||source.kind!=0u||source.cut_count<2u||source.cluster_count<4u)continue;
                // Keep emissive geometry exact, including the sampled
                // source positions used by the direct-lighting cubemaps.
                if(source.cluster_material<materials.size()) {
                    const auto &e=materials[source.cluster_material].emission;
                    if(e[0]>0.f||e[1]>0.f||e[2]>0.f)continue;
                }
                auto exact_lo=xyz(boxes[2u*exact]),exact_hi=xyz(boxes[2u*exact+1u]);
                auto extent=exact_hi-exact_lo;
                float diagonal=std::sqrt(dot_cpu(extent,extent));
                if(!(diagonal>0.f))continue;
                const double exact_cost=leaf_cost(exact);
                // Only use a real complete uniform triangle cut with
                // bounded local error, meaningful savings and no increase
                // in the cluster-area/triangle traversal cost proxy.
                for(U level=source.cut_count-1u;level>0u;--level) {
                    if(uint64_t(index)+level>=scene.basic_draws.size())break;
                    const auto &cut=scene.basic_draws[index+level];
                    if(cut.source_draw!=index||cut.kind!=0u||cut.dag_group!=INVALID||
                        !cut.cluster_count||!cut.triangles||!std::isfinite(cut.error)||
                        cut.error<0.f||cut.error>diagonal*.0025f||
                        double(cut.triangles)>double(source.triangles)*.8)continue;
                    // Bound optional work and storage before decoding.
                    uint64_t remaining=lod_budget-(bytes()-base_bytes);
                    uint64_t estimate=uint64_t(cut.cluster_count)*132u+
                        (uint64_t(cut.triangles)/TRIANGLES_PER_BOX+cut.cluster_count)*2u*sizeof(F4);
                    if(estimate>remaining)continue;
                    size_t old_groups=triangle_boxes.size(),old_nodes=nodes.size();
                    size_t old_wide=wide_children.size(),old_leaves=wide_leaves.size();
                    size_t word_limit=old_groups+size_t(remaining/sizeof(F4));
                    collect(cut,word_limit);
                    if(clusters.empty()) {triangle_boxes.resize(old_groups);continue;}
                    bool valid=true;
                    for(const auto &c:clusters) {
                        for(U axis=0u;axis<3u;++axis)
                            valid=valid&&c.lo[axis]>=exact_lo[axis]&&c.hi[axis]<=exact_hi[axis];
                        if(c.count>TRIANGLES_PER_BOX&&c.child==INVALID)valid=false;
                    }
                    if(!valid){triangle_boxes.resize(old_groups);continue;}
                    U coarse=build(clusters,0u,clusters.size());
                    if(leaf_cost(coarse)<exact_cost*.9) {
                        U wide=collapse(coarse,INVALID,false,blas_roots,wide_roots);
                        if(bytes()-base_bytes<=lod_budget) {
                            reflection_roots[i]=wide;
                            reflection_errors[i]=cut.error;
                            nodes.resize(old_nodes);boxes.resize(old_nodes*2u);
                            break;
                        }
                    }
                    nodes.resize(old_nodes);boxes.resize(old_nodes*2u);
                    wide_children.resize(old_wide);wide_parents.resize(old_wide);wide_boxes.resize(old_wide*6u);
                    wide_leaves.resize(old_leaves);triangle_boxes.resize(old_groups);
                }
            }
            // TLAS bounds remain conservative for both cuts. Its exact
            // root indices are sorted in construction order.
            for(size_t i=blas_leaf_count;i<top_leaf_end;++i) {
                auto &leaf=wide_leaves[i];
                auto it=std::lower_bound(wide_roots.begin(),wide_roots.end(),leaf.w);
                if(it==wide_roots.end()||*it!=leaf.w)throw std::runtime_error("Missing reflection source");
                size_t source=size_t(it-wide_roots.begin());
                leaf.x=reflection_roots[source];
                // TLAS leaf: optional cut, instance, world error, exact root.
                leaf.z=std::bit_cast<U>(std::bit_cast<float>(leaf.z)*reflection_errors[source]);
            }
            std::vector<F4>().swap(boxes);std::vector<I4>().swap(nodes);
            bounds=upload(gpu,stream,wide_boxes);
            triangle_bounds=upload(gpu,stream,triangle_boxes);
            metadata=upload(gpu,stream,wide_children);
            leaves=upload(gpu,stream,wide_leaves);
            parents=upload(gpu,stream,wide_parents);
            std::vector<F4>().swap(wide_boxes);std::vector<F4>().swap(triangle_boxes);
            std::vector<I4>().swap(wide_children);std::vector<I4>().swap(wide_leaves);
            std::vector<U>().swap(wide_parents);
        }
    };

    struct Ray
    {
        Float3 origin, direction, inverse;
        Bool3 parallel;
        UInt x, y, z;
        Float sx, sy, sz;

        Ray(Float3 o, Float3 d) : origin(o), direction(d), inverse(make_float3(0.f)), parallel(abs(d)<make_float3(1e-20f)),
            x(0u),y(0u),z(0u),sx(0.f),sy(0.f),sz(0.f)
        {
            for(U a=0u;a<3u;++a)inverse[a]=ite(parallel[a],0.f,1.f/ite(parallel[a],1.f,d[a]));
            if_(abs(d.y)>abs(d.x),[&]{z=1u;});
            if_(abs(d.z)>abs(d[z]),[&]{z=2u;});
            x=ite(z==2u,0u,z+1u); y=ite(x==2u,0u,x+1u);
            if_(d[z]<0.f,[&]{UInt q=x;x=y;y=q;});
            sz=1.f/d[z];sx=d[x]*sz;sy=d[y]*sz;
        }

        Bool box(Float3 lo, Float3 hi, Float far_t) const
        {
            // Vector slab arithmetic; only a per-axis select for parallel
            // rays. Avoid divergent control flow at every BVH node.
            Float3 a=(lo-origin)*inverse,b=(hi-origin)*inverse;
            Float3 guard=max(abs(a),abs(b))*4e-7f;
            Float3 near_t=min(a,b)-guard,far_plane=max(a,b)+guard;
            Bool valid=true;
            for(U i=0u;i<3u;++i) {
                valid=valid&(!parallel[i]|((origin[i]>=lo[i])&(origin[i]<=hi[i])));
                near_t[i]=ite(parallel[i],0.f,near_t[i]);
                far_plane[i]=ite(parallel[i],far_t,far_plane[i]);
            }
            Float start=max(0.f,max(near_t.x,max(near_t.y,near_t.z)));
            Float end=min(far_t,min(far_plane.x,min(far_plane.y,far_plane.z)));
            return valid&(start<=end);
        }

        // Four independent child bounds, stored in axis-major float4s.
        // Return each entry distance, or a value beyond any trace limit.
        Float4 boxes4(const Buffer<F4> &bounds,UInt node,Float best) const
        {
            Float4 near_t=make_float4(0.f),far_t=make_float4(best);
            for(U axis=0u;axis<3u;++axis) {
                auto lo=bounds->read(node*6u+axis),hi=bounds->read(node*6u+axis+3u);
                Float4 a=(lo-origin[axis])*inverse[axis],b=(hi-origin[axis])*inverse[axis];
                Float4 guard=max(abs(a),abs(b))*4e-7f;
                near_t=max(near_t,ite(parallel[axis],make_float4(0.f),min(a,b)-guard));
                far_t=min(far_t,ite(parallel[axis],make_float4(best),max(a,b)+guard));
                for(U k=0u;k<4u;++k)
                    near_t[k]=ite(parallel[axis]&((origin[axis]<lo[k])|(origin[axis]>hi[k])),
                        Float(1e31f),near_t[k]);
            }
            for(U k=0u;k<4u;++k)
                near_t[k]=ite(near_t[k]<=far_t[k],near_t[k],Float(1e31f));
            return near_t;
        }

        Float3 project(Float3 p) const
        {
            auto q=p-origin;Float d=q[z];
            return make_float3(q[x]-sx*d,q[y]-sy*d,d*sz);
        }

        Float intersect(const Vertices &v, Float best) const
        {
            auto a=project(v.a),b=project(v.b),c=project(v.c);
            auto edge=[](Float x,Float y,Float z,Float w){Float p=z*w;return fma(x,y,-p)+fma(-z,w,p);};
            Float u=edge(c.x,b.y,c.y,b.x),v0=edge(a.x,c.y,a.y,c.x),w=edge(b.x,a.y,b.y,a.x);
            Float det=u+v0+w,result=best;
            Bool mixed=((u<0.f)|(v0<0.f)|(w<0.f))&((u>0.f)|(v0>0.f)|(w>0.f));
            if_(!mixed&(det!=0.f),[&]{
                Float scaled=u*a.z+v0*b.z+w*c.z;
                Float sign=ite(det<0.f,-1.f,1.f);
                if_((scaled*sign>0.f)&(scaled*sign<best*abs(det)),[&]{result=scaled/det;});
            });
            return result;
        }
    };

    struct Hit { UInt id, instance; Float distance; };

    struct Tracer
    {
        const Decoder &decoder;
        const Geometry &geometry;

        // Parent-threaded BVH4 traversal: no per-ray traversal array and
        // no depth limit. Test all four child boxes together; on ascent
        // resume at the next sibling using the current closest distance.
        template<typename Leaf>
        void walk(const Ray &ray,UInt root,Hit &hit,Leaf leaf) const
        {
            UInt node=root,first=0u,depth=0u,pending=0u;
            loop([&]{
                if_(node==INVALID,[&]{break_();});
                Bool descended=false;
                // A single register records whether an ancestor has any
                // potentially intersecting siblings. Deeper trees retain
                // the original conservative parent-threaded traversal.
                UInt bit=1u<<min(depth,31u);
                if_((first<4u)&((first==0u)|(depth>=32u)|((pending&bit)!=0u)),[&]{
                    auto refs=geometry.metadata->read(node);
                    auto near_t=ray.boxes4(geometry.bounds,node,hit.distance);
                    UInt mask=0u;
                    for(U k=0u;k<4u;++k)
                        mask|=ite((refs[k]!=INVALID)&(near_t[k]<=hit.distance),UInt(1u<<k),UInt(0u));
                    for(auto lane:dynamic_range(first,4u)) {
                        UInt ref=refs[lane];
                        if_(((mask&(1u<<lane))!=0u)&(near_t[lane]<=hit.distance),[&]{
                            if_((ref&Geometry::LEAF_BIT)!=0u,[&]{
                                leaf(geometry.leaves->read(ref&~Geometry::LEAF_BIT),near_t[lane]);
                            }).else_([&]{
                                if_(depth<32u,[&]{
                                    pending=(pending&~bit)|ite((mask>>(lane+1u))!=0u,bit,UInt(0u));
                                });
                                node=ref;first=0u;depth+=1u;descended=true;break_();
                            });
                        });
                    }
                });
                if_(!descended,[&]{
                    UInt parent=geometry.parents->read(node);
                    node=ite(parent==INVALID,UInt(INVALID),parent/4u);
                    first=parent%4u+1u;
                    depth=depth-ite(depth>0u,1u,0u);
                });
            });
        }

        Hit trace(Float3 origin,Float3 direction,UInt receiver,UInt instance,
            Float spread=Float(0.f),Float width=Float(0.f)) const
        {
            Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
            Ray world(origin,direction);
            walk(world,UInt(geometry.root),hit,[&](UInt4 meta,Float entry){
                auto m=decoder.transform(meta.y);
                if_(abs(m.det)>1e-20f,[&]{
                    Float inverse_det=1.f/m.det;
                    Ray ray(m.local_point(origin,inverse_det),m.local_vector(direction,inverse_det));
                    // A zero spread denotes an exact shadow ray. Decide once
                    // per instance, before traversing either complete cut.
                    Bool coarse=(spread>0.f)&(meta.y!=instance)&(as<float>(meta.z)<=width+entry*spread);
                    UInt blas=ite(coarse,meta.x,meta.w);
                    walk(ray,blas,hit,[&](UInt4 leaf,Float){
                        auto rec=decoder.clusters->read(leaf.y);
                        UInt page=decoder.table->read(rec.x);
                        if_(page!=INVALID,[&]{
                            auto c=decoder.cluster(page,rec.y,leaf.y);
                            auto channels=decoder.position_channels(c);
                            constexpr U N=Geometry::TRIANGLES_PER_BOX;
                            Bool grouped=leaf.w!=INVALID;
                            UInt groups=ite(grouped,(leaf.z+N-1u)/N,1u);
                            for(auto group:dynamic_range(groups)) {
                                Bool intersects=true;
                                if_(grouped,[&]{
                                    UInt at=leaf.w+group*2u;
                                    intersects=ray.box(geometry.triangle_bounds->read(at).xyz(),
                                        geometry.triangle_bounds->read(at+1u).xyz(),hit.distance);
                                });
                                if_(intersects,[&]{
                                    UInt first=ite(grouped,group*N,0u),end=ite(grouped,min((group+1u)*N,leaf.z),leaf.z);
                                    for(auto t:dynamic_range(first,end)) {
                                        UInt id=leaf.y*LANES+t;
                                        if_((id!=receiver)|(meta.y!=instance),[&]{
                                            Float distance=ray.intersect(decoder.vertices(c,t,channels),hit.distance);
                                            if_(distance<hit.distance,[&]{
                                                hit.distance=distance;hit.id=id;hit.instance=meta.y;
                                            });
                                        });
                                    }
                                });
                            }
                        });
                    });
                });
            });
            return hit;
        }
    };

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

        Float3 color(const Surface &s,Float4 m,Bool model,const Decoder &decoder) const
        {
            Float3 result=make_float3(0.f);
            if_(model,[&]{
                // Only lit surfaces require the packed UV channels or
                // instance color. Do not fetch them in surface().
                Bool sampled=false;
                if (texture_count) if_(s.textured&(m.w>=0.f)&(m.w<float(texture_count)),[&]{
                    Float2 tex=s.bary_or_uv;
                    if(!s.rasterized) {
                        auto v=s.vertices;
                        auto us=decoder.channel3(s.cluster,5u,v.x,v.y,v.z);
                        auto vs=decoder.channel3(s.cluster,6u,v.x,v.y,v.z);
                        auto b=s.bary_or_uv;
                        Float3 bary=make_float3(1.f-b.x-b.y,b.x,b.y);
                        tex=make_float2(dot(make_float3(as<float>(us.x),as<float>(us.y),as<float>(us.z)),bary),
                            dot(make_float3(as<float>(vs.x),as<float>(vs.y),as<float>(vs.z)),bary));
                    }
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

    static constexpr U INVALID = cubemap::INVALID;
    static constexpr U SIDE = cubemap::SIDE, SUN_SIDE = cubemap::SUN_SIDE, STEP = cubemap::STEP;
    cubemap::Decoder _decoder;
    cubemap::Geometry _geometry;
    cubemap::Materials _materials;
    cubemap::Tracer _tracer;
    Image _image, _exact, _preview_color;
    HitImage _cube,_sun,_preview;

    using CaptureShader = luisa::compute::Shader2D<F3,F3,F3,F3,U,U,U>;
    using SunShader = luisa::compute::Shader2D<F3,F3,F3,F3,U>;
    using PreviewShader = luisa::compute::Shader2D<F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    using ResolveShader = luisa::compute::Shader2D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    using ExactShader = luisa::compute::Shader2D<Image,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U,U>;
    CaptureShader _capture;
    SunShader _capture_sun;
    PreviewShader _trace_preview;
    ResolveShader _resolve;
    luisa::compute::Shader2D<Image,F3,F3,F3,F3,F3,F3,F3,F3,U,U,U,U> _direct;
    ExactShader _trace_exact;
    luisa::compute::Shader2D<> _publish;
    luisa::compute::Event _done;
    bool _inflight=false, _exact_valid=false, _turn=false;
    U _faces=0u, _light_faces=0u, _cube_row=0u, _cube_atlas=INVALID;
    U _sun_rows=0u, _exact_rows=0u;
    bool _has_emission=false;
    F3 _probe, _sun_f{}, _sun_r{}, _sun_u{};
    float _azimuth=-1000.f, _elevation=-1000.f;
    float _radius, _bias;
    Clock::time_point _last_motion=Clock::now();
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

    luisa::compute::UInt4 probe(luisa::compute::Float3 p,luisa::compute::Float3 direction,luisa::compute::UInt faces)
    {
        using namespace luisa::compute;
        Float3 lo=cubemap::constant(_geometry.lo),hi=cubemap::constant(_geometry.hi);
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
            auto q=p+direction*max(t,0.f)-cubemap::constant(_probe);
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

    luisa::compute::Float2 sun_extent(luisa::compute::Float3 r,luisa::compute::Float3 u)
    {
        using namespace luisa::compute;
        auto half=cubemap::constant((_geometry.hi-_geometry.lo)*.5f);
        return max(make_float2(dot(abs(r),half),dot(abs(u),half))*1.01f,make_float2(.001f));
    }

    luisa::compute::Float sun_visibility(const cubemap::Surface &surface,const Lighting &light)
    {
        using namespace luisa::compute;
        auto p=surface.position,n=surface.geometric;
        auto extent=sun_extent(light.r,light.u);
        auto texel=extent*(2.f/float(SUN_SIDE));
        Float footprint=max(texel.x,texel.y);
        Float den=dot(n,light.f);
        Float incidence=max(-den,.01f);
        auto delta=p+n*(.2f*min(texel.x,texel.y))+light.f*(2.f*_radius)-cubemap::constant(_probe);
        auto uv=make_float2(dot(delta,light.r),-dot(delta,light.u))/extent;
        auto pixel=(uv*.5f+.5f)*float(SUN_SIDE)-.5f;
        // The fit has a 1% border. Clamp once for the complete 3x3 footprint.
        auto cell=clamp(floor(pixel+.5f),make_float2(1.f),make_float2(float(SUN_SIDE-2u)));
        auto offset=clamp(pixel-cell,make_float2(-.5f),make_float2(.5f));
        auto first=cast<luisa::uint2>(cell)-1u;
        Float depth=dot(delta,light.f);
        Float2 slopes=make_float2(dot(n,light.r),-dot(n,light.u))*texel/incidence;
        Float self_bias=min((surface.lod_error+.25f*footprint)/incidence,2.f*footprint);
        // Quadratic B-spline PCF gives continuous weights across texels.
        // At grazing angles a receiver plane can extend far behind an
        // unrelated edge. Limit that extrapolation without undoing the
        // near-side correction needed to avoid self-shadow stripes.
        auto weights=[](Float x) {
            return make_float3(.5f*(.5f-x)*(.5f-x),.75f-x*x,.5f*(.5f+x)*(.5f+x));
        };
        auto wx=weights(offset.x),wy=weights(offset.y);
        Float result=0.f;
        for(U y=0u;y<3u;++y)for(U x=0u;x<3u;++x) {
            auto caster=_sun->read(first+make_uint2(x,y));
            Bool same=caster.y==surface.instance;
            Float slope=dot(make_float2(float(x)-1.f,float(y)-1.f)-offset,slopes);
            Float correction=ite(same,min(slope,footprint),clamp(slope,-footprint,footprint));
            Float bias=3.f*_bias+ite(same,self_bias,0.f);
            result+=ite(depth+correction<=as<float>(caster.x)+bias,wx[x]*wy[y],0.f);
        }
        return clamp(result,0.f,1.f);
    }

    luisa::compute::Float source_visibility(luisa::compute::Float3 p,luisa::compute::Float3 normal,F3 source,U index)
    {
        using namespace luisa::compute;
        auto delta=p+normal*_bias-cubemap::constant(source);
        auto [face,uv]=cubemap::coordinates(delta);
        auto pixel=(uv*.5f+.5f)*float(SIDE)-.5f;
        auto cell=floor(pixel),frac=pixel-cell;
        Float distance=length(delta),result=0.f;
        for (U k=0u;k<4u;++k)
        {
            auto pos=clamp(cell+make_float2(float(k&1u),float(k>>1u)),make_float2(0.f),make_float2(float(SIDE-1u)));
            auto ray=face_direction(face,(pos+.5f)*(2.f/float(SIDE))-1.f);
            Float den=dot(ray,normal),t=distance;
            if_(abs(den)>1e-6f,[&]{Float q=dot(delta,normal)/den;if_(q>0.f,[&]{t=q;});});
            Float stored=as<float>(_cube->read(make_uint2(face*SIDE+cast<U>(pos.x),(index+1u)*SIDE+cast<U>(pos.y))).z);
            Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
            result+=ite(t<=stored+max(4.f*_bias,distance*.0005f),w,0.f);
        }
        return result;
    }

    luisa::compute::Float3 diffuse(const cubemap::Surface &surface,const Lighting &lights)
    {
        using namespace luisa::compute;
        auto mat=surface.material_data;
        Float3 incoming=make_float3(0.f);
        if_((lights.flags&1u)!=0u,[&]{
            Float cosine=max(dot(surface.normal,-lights.f),0.f);
            if_((cosine>0.f)&(dot(surface.geometric,-lights.f)>0.f),[&]{
                Float visibility=1.f;
                if_((lights.flags&2u)!=0u,[&]{visibility=sun_visibility(surface,lights);});
                incoming+=lights.sun*(cosine*visibility/cubemap::PI);
            });
        });
        for (U k=0u;k<_geometry.light_count;++k)
        {
            const auto &s=_geometry.lights[k];
            if_(lights.lights>k,[&]{
                auto d=cubemap::constant(s.position)-surface.position;
                Float d2=dot(d,d),nd=dot(surface.normal,d),gd=dot(surface.geometric,d);
                if_((d2>_bias*_bias)&(nd>0.f)&(gd>0.f),[&]{
                    Float sd=abs(dot(cubemap::constant(s.normal),d));
                    auto vis=source_visibility(surface.position,surface.geometric,s.position,k);
                    incoming+=cubemap::constant(s.flux)*(nd*sd*vis/(d2*cubemap::PI*max(d2+s.area/cubemap::PI,_bias*_bias)));
                });
            });
        }
        Float3 result=make_float3(0.f);
        if_((incoming.x>0.f)|(incoming.y>0.f)|(incoming.z>0.f),[&]{
            result=_materials.color(surface,mat,lights.model,_decoder)*incoming;
        });
        return cubemap::safe_rgb(result);
    }

    static luisa::compute::Float3 reflected_direction(const cubemap::Surface &s,luisa::compute::Float3 ray)
    {
        using namespace luisa::compute;
        Float3 n=s.normal;
        auto r=ray-2.f*dot(ray,n)*n;
        if_((dot(n,-ray)<=1e-5f)|(dot(r,s.geometric)<=0.f),[&]{n=s.geometric;});
        return normalize(ray-2.f*dot(ray,n)*n);
    }

    // A bounded current-frame depth search. Match the first crossing,
    // refine the pixel and reject disocclusions instead of borrowing history.
    luisa::compute::Float4 preview(const cubemap::Surface &s,luisa::compute::Float3 ray,
        luisa::compute::Float depth,luisa::compute::Float3 eye,luisa::compute::Float3 f,
        luisa::compute::Float3 r,luisa::compute::Float3 u,const Lighting &lights)
    {
        using namespace luisa::compute;
        auto d=reflected_direction(s,ray);
        auto size=make_float2(float(_decoder.buffers.width),float(_decoder.buffers.height));
        auto view=[&](Float3 v) {
            return make_float3(dot(v,r)/dot(r,r),-dot(v,u)/dot(u,u),dot(v,f));
        };
        auto start=view(s.position-eye),step=view(d);
        Float pixel=max(depth*(2.f*length(u)/float(_decoder.buffers.height)),1e-6f);
        Float lo=0.f,hi=2.f*pixel;
        UInt2 hit=make_uint2(INVALID);
        auto project=[&](Float t) {
            auto v=start+step*t;
            return make_float3((v.xy()*(.5f/max(v.z,1e-6f))+.5f)*size,v.z);
        };
        // Both early exits need an enclosing shader loop. range() unrolls on the host.
        for(auto i:dynamic_range(16u)) {
            auto q=project(hi);
            if_((q.z<=1e-6f)|(q.x<0.f)|(q.y<0.f)|(q.x>=size.x)|(q.y>=size.y),[&]{break_();});
            auto m=_decoder.visibility(cast<luisa::uint2>(q.xy()));
            if_((m.x!=INVALID)&((m.x!=s.id)|(m.z!=s.instance))&(q.z>=as<float>(m.y)),[&]{
                for(auto j:range(4u)) {
                    Float mid=(lo+hi)*.5f;
                    auto b=project(mid);
                    auto v=_decoder.visibility(cast<luisa::uint2>(clamp(b.xy(),make_float2(0.f),size-1.f)));
                    if_((v.x!=INVALID)&((v.x!=s.id)|(v.z!=s.instance))&(b.z>=as<float>(v.y)),
                        [&]{hi=mid;}).else_([&]{lo=mid;});
                }
                auto b=project(hi);
                auto xy=cast<luisa::uint2>(clamp(b.xy(),make_float2(0.f),size-1.f));
                auto v=_decoder.visibility(xy);
                if_((v.x!=INVALID)&(abs(b.z-as<float>(v.y))<2.f*pixel+hi-lo),[&]{hit=xy;});
                break_();
            });
            lo=hi;hi*=1.6f;
        }
        Float4 result=make_float4(0.f);
        if_(hit.x!=INVALID,[&]{
            _decoder.primary(hit,eye,f,r,u,_materials.data,_materials.count,lights.model,Bool(true),
                [&](const cubemap::Surface &q,Float3,Float){
                    if_((dot(q.geometric,d)<0.f)&(dot(q.position-s.position,s.geometric)>pixel*.25f),[&]{
                        result=make_float4(diffuse(q,lights)+q.material_data.xyz(),1.f);
                    });
                });
        });
        if_((result.w==0.f)&(lights.faces!=0u),[&]{
            auto sample=probe(s.position,d,lights.faces);
            // A completed empty texel is a real miss. An unbaked face is unknown.
            if_(sample.w!=INVALID,[&]{
                if_(sample.x==INVALID,[&]{result.w=1.f;}).else_([&]{
                    auto xy=make_float2(cast<float>(sample.w%SIDE),cast<float>((sample.w/SIDE)%SIDE));
                    auto dir=face_direction(sample.w/(SIDE*SIDE),(xy+.5f)*(2.f/float(SIDE))-1.f);
                    auto p=cubemap::constant(_probe)+dir*as<float>(sample.z);
                    if_(dot(p-s.position,s.geometric)>0.f,[&]{
                        _decoder.surface(sample.x,sample.y,p,d,_materials.data,_materials.count,lights.model,Bool(true),
                            [&](const cubemap::Surface &q){result=make_float4(diffuse(q,lights)+q.material_data.xyz(),1.f);});
                    });
                });
            });
        });
        return result;
    }

    luisa::compute::Float3 reflection(const cubemap::Surface &s,luisa::compute::Float3 ray,const Lighting &lights,
        luisa::compute::Float spread,luisa::compute::Float depth)
    {
        using namespace luisa::compute;
        Float3 result=make_float3(0.f);
        auto direction=reflected_direction(s,ray);
        Float eps=max(1e-5f,1e-6f*max(abs(s.position.x),max(abs(s.position.y),abs(s.position.z))));
        auto origin=s.position+s.geometric*eps;
        if_(dot(direction,s.geometric)>0.f,[&]{
            auto q=_tracer.trace(origin,direction,s.id,s.instance,spread,depth*spread);
            if_(q.id!=INVALID,[&]{
                _decoder.surface(q.id,q.instance,origin+direction*q.distance,direction,
                    _materials.data,_materials.count,lights.model,((lights.flags&1u)!=0u)|(lights.lights!=0u),
                    [&](const cubemap::Surface &secondary){
                    result=diffuse(secondary,lights)+secondary.material_data.xyz();
                });
            });
        });
        return cubemap::safe_rgb(result);
    }

    static luisa::compute::Float fresnel_weight(const cubemap::Surface &s,luisa::compute::Float3 ray,luisa::compute::Float mirror)
    {
        using namespace luisa::compute;
        Float3 n=s.normal;
        auto d=ray-2.f*dot(ray,n)*n;
        if_((dot(n,-ray)<=1e-5f)|(dot(d,s.geometric)<=0.f),[&]{n=s.geometric;});
        Float x=1.f-clamp(dot(n,-ray),0.f,1.f),x2=x*x;
        return mirror+(1.f-mirror)*x2*x2*x;
    }

    template<bool Reflective=true,bool Interactive=false,typename Reflect>
    void shade(luisa::compute::ImageFloat &output,luisa::compute::UInt2 xy,luisa::compute::Float3 eye,
        luisa::compute::Float3 f,luisa::compute::Float3 r,luisa::compute::Float3 u,
        luisa::compute::Float mirror,const Lighting &lights,Reflect reflect)
    {
        using namespace luisa::compute;
        Float3 rgb=make_float3(0.f);
        Bool need_normal=((lights.flags&1u)!=0u)|(lights.lights!=0u);
        if constexpr(Reflective)need_normal=need_normal|(mirror>0.f);
        _decoder.primary(xy,eye,f,r,u,_materials.data,_materials.count,lights.model,need_normal,[&](const cubemap::Surface &s,Float3 ray,Float z){
            auto emission=s.material_data.xyz();
            Float3 direct=make_float3(0.f);
            if constexpr(Interactive)direct=diffuse(s,lights);
            else if_(mirror!=1.f,[&]{direct=diffuse(s,lights);});
            rgb=emission+direct;
            if constexpr(Reflective) if_(mirror>0.f,[&]{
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
            });
        });
        output.write(xy,cubemap::display_color(rgb));
    }

    void shaders(luisa::compute::Device &gpu)
    {
        using namespace luisa::compute;
        _capture=gpu.compile<2>([&](Float3 eye,Float3 f,Float3 r,Float3 u,UInt atlas,UInt face,UInt row){
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            auto d=pixel_ray(xy,luisa::make_uint2(SIDE),f,r,u);
            Float offset=ite(atlas==0u,0.f,_bias);
            auto hit=_tracer.trace(eye+d*offset,d,UInt(INVALID),UInt(INVALID),ite(atlas==0u,1.f/float(SIDE),0.f));
            _cube->write(make_uint2(face*SIDE+xy.x,atlas*SIDE+xy.y),make_uint4(hit.id,hit.instance,as<U>(hit.distance+offset),0u));
        });
        _capture_sun=gpu.compile<2>([&](Float3 eye,Float3 f,Float3 r,Float3 u,UInt row){
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            auto uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)*(2.f/float(SUN_SIDE))-1.f;
            auto extent=sun_extent(r,u);
            auto origin=eye+r*(uv.x*extent.x)-u*(uv.y*extent.y);
            auto hit=_tracer.trace(origin,f,UInt(INVALID),UInt(INVALID));
            _sun->write(xy,make_uint4(as<U>(hit.distance),hit.instance,0u,0u));
        });
        _trace_preview=gpu.compile<2>([&](Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sf,Float3 sr,Float3 su,
            Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            auto cell=dispatch_id().xy();
            auto xy=min(cell*STEP+STEP/2u,make_uint2(_decoder.buffers.width-1u,_decoder.buffers.height-1u));
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            Float4 color=make_float4(0.f);
            UInt2 receiver=make_uint2(INVALID);
            _decoder.primary<true>(xy,eye,f,r,u,_materials.data,_materials.count,lighting.model,Bool(true),[&](const cubemap::Surface &s,Float3 ray,Float depth){
                if_(fresnel_weight(s,ray,mirror)>cubemap::PREVIEW_MIN_FRESNEL,[&]{
                    auto sample=preview(s,ray,depth,eye,f,r,u,lighting);
                    if_(sample.w>0.f,[&]{
                        receiver=make_uint2(s.instance,as<U>(depth));
                        auto n=clamp(s.normal*.5f+.5f,make_float3(0.f),make_float3(1.f))*255.f+.5f;
                        Float encoded=cast<float>(1u+cast<U>(n.x)+(cast<U>(n.y)<<8u)+(cast<U>(n.z)<<16u));
                        color=make_float4(cubemap::safe_rgb(sample.xyz()),encoded);
                    });
                });
            });
            _preview->write(cell,make_uint4(receiver,0u,0u));
            _preview_color->write(cell,color);
        });
        _direct=gpu.compile<2>([&](ImageFloat output,Float3 eye,Float3 f,Float3 r,Float3 u,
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
                if_((id!=INVALID)&(id/cubemap::LANES<_decoder.buffers.cluster_capacity)&
                    (instance!=INVALID)&(instance<U(_decoder.colors.size()))&
                    cubemap::finite(z)&(z>0.f)&(z<1e29f),[&]{
                    auto meta=_decoder.info->read(id/cubemap::LANES);
                    if_(id%cubemap::LANES<meta.x,[&]{rgb=_materials.material(meta.w).xyz();});
                });
                output.write(xy,cubemap::display_color(rgb));
            }).else_([&]{
                shade<false>(output,xy,eye,f,r,u,Float(0.f),lighting,
                    [](const cubemap::Surface &,Float3,Float){return make_float3(0.f);});
            });
        });
        _resolve=gpu.compile<2>([&](ImageFloat output,ImageUInt samples,Float3 eye,Float3 f,Float3 r,Float3 u,
            Float3 sun,Float3 sf,Float3 sr,Float3 su,Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            auto xy=dispatch_id().xy();
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            shade<true,true>(output,xy,eye,f,r,u,mirror,lighting,[&](const cubemap::Surface &s,Float3,Float depth){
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
                        if_(m.x==s.instance,[&]{
                            auto v=_preview_color->read(c);
                            if_(v.w>0.f,[&]{
                                UInt bits=cast<U>(v.w)-1u;
                                auto n=make_float3(cast<float>(bits&255u),cast<float>((bits>>8u)&255u),cast<float>((bits>>16u)&255u))*(2.f/255.f)-1.f;
                                Float relative=abs(as<float>(m.y)-depth)/max(abs(depth),1e-4f);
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
            });
        });
        _trace_exact=gpu.compile<2>([&](ImageFloat output,
            Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sf,Float3 sr,Float3 su,
            Float mirror,UInt flags,UInt faces,UInt lights,UInt model,UInt row){
            set_block_size(8u,8u);
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            // Half a vertical pixel in world units per unit of ray distance.
            Float spread=length(u)/float(_decoder.buffers.height);
            shade(output,xy,eye,f,r,u,mirror,lighting,[&](const cubemap::Surface &s,Float3 ray,Float depth){
                return reflection(s,ray,lighting,spread,depth);
            });
        });
        _publish=gpu.compile<2>([&]{
            auto xy=dispatch_id().xy();_image->write(xy,_exact->read(xy));
        });
    }

    void sun_basis()
    {
        float a=settings.sun_azimuth*cubemap::PI/180.f,e=settings.sun_elevation*cubemap::PI/180.f;
        _sun_f=cubemap::f3(-std::cos(e)*std::cos(a),-std::sin(e),-std::cos(e)*std::sin(a));
        _sun_r=cubemap::f3(-std::sin(a),0.f,std::cos(a));
        _sun_u=cubemap::cross_cpu(_sun_f,_sun_r);
    }

    bool bake(luisa::compute::Stream &stream,bool &dirty)
    {
        // Submit at most one bounded offscreen tile per idle frame. No
        // second Nanite renderer, visibility history or geometry upload.
        if (settings.sun_enabled && settings.sun_strength>0.f && _sun_rows<SUN_SIDE)
        {
            U rows=std::min(4u,SUN_SIDE-_sun_rows);
            stream<<_capture_sun(_probe-_sun_f*(2.f*_radius),_sun_f,_sun_r,_sun_u,_sun_rows)
                .dispatch(luisa::make_uint2(SUN_SIDE,rows));
            _sun_rows+=rows;dirty|=_sun_rows==SUN_SIDE;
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
                else {++_light_faces;dirty|=_light_faces%6u==0u;}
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
          _tracer{_decoder,_geometry}
    {
        using namespace luisa::compute;
        auto size=luisa::make_uint2(_decoder.buffers.width,_decoder.buffers.height);
        auto grid=luisa::make_uint2((size.x+STEP-1u)/STEP,(size.y+STEP-1u)/STEP);
        _has_emission=std::any_of(materials.begin(),materials.end(),[](const auto &m){
            return m.emission[0]>0.f||m.emission[1]>0.f||m.emission[2]>0.f;
        });
        _decoder.prepare_cache(gpu,stream,renderer);
        // Display-ready output, with the original tonemap applied in shade().
        _image=gpu.create_image<float>(PixelStorage::BYTE4,size);
        _exact=gpu.create_image<float>(PixelStorage::BYTE4,size);
        _preview_color=gpu.create_image<float>(PixelStorage::FLOAT4,grid);
        _preview=gpu.create_image<U>(PixelStorage::INT2,grid);
        _cube=gpu.create_image<U>(PixelStorage::INT4,luisa::make_uint2(6u*SIDE,(1u+_geometry.light_count)*SIDE));
        _sun=gpu.create_image<U>(PixelStorage::INT2,luisa::make_uint2(SUN_SIDE));
        _done=gpu.create_event();
        _probe=(_geometry.lo+_geometry.hi)*.5f;
        auto extent=_geometry.hi-_geometry.lo;
        _radius=std::max(.505f*std::sqrt(cubemap::dot_cpu(extent,extent)),.1f);
        _bias=std::max(.0001f,_radius*1e-5f);
        shaders(gpu);
    }

    Cubemap(const Cubemap &)=delete;
    Cubemap &operator=(const Cubemap &)=delete;

    const Image &image() const noexcept { return _image; }

    cubemap::Progress progress() const
    {
        return {_faces,_light_faces,_geometry.light_count*6u,_sun_rows,
            _exact_rows,_decoder.buffers.height,Clock::now()-_last_motion<std::chrono::milliseconds(160),!_exact_valid};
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
        }
        if (_inflight && _done.is_completed())_inflight=false;
        bool settled=now-_last_motion>=std::chrono::milliseconds(160);
        const auto size=_image.size();
        auto eye=cubemap::f3(camera.position[0],camera.position[1],camera.position[2]);
        auto f=cubemap::f3(camera.forward[0],camera.forward[1],camera.forward[2]);
        auto r=cubemap::f3(camera.right[0],camera.right[1],camera.right[2])*(camera.tan_half_fov_y*float(size.x)/float(size.y));
        auto u=cubemap::f3(camera.up[0],camera.up[1],camera.up[2])*camera.tan_half_fov_y;
        auto color=[](const std::array<float,3> &v){return cubemap::f3(v[0],v[1],v[2]);};
        auto sun=color(settings.sun_color)*(settings.sun_enabled?settings.sun_strength:0.f);
        // The shadow map is published atomically. Moving before it is ready
        // must not turn off the sun or sample stale rows after a rotation.
        auto flags=[&]{return U(settings.sun_enabled && settings.sun_strength>0.f)|(_sun_rows==SUN_SIDE?2u:0u);};

        const bool reflective=settings.reflectivity>0.f&&(_has_emission||(flags()&1u));
        if (dirty) {_exact_valid=!reflective;_exact_rows=0u;}
        bool published=false;
        if (settled && !_inflight && !dirty && !_exact_valid && _exact_rows==size.y)
        {
            stream<<_publish().dispatch(size);
            _exact_valid=true;published=true;
        }

        bool submitted=false;
        if (settled && !_inflight && (_has_emission||(flags()&1u)))
        {
            if (_turn || _exact_valid || dirty)submitted=bake(stream,dirty);
            if (!submitted && !dirty && !_exact_valid && _exact_rows<size.y)
            {
                // Keep one unfinished idle strip from blocking the first
                // moving frame behind a large full-resolution trace.
                U rows=std::min(std::max(1u,8192u/size.x),size.y-_exact_rows);
                stream<<_trace_exact(_exact,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                    settings.reflectivity,flags(),_faces,_light_faces/6u,U(settings.model_materials),_exact_rows)
                    .dispatch(luisa::make_uint2(size.x,rows));
                _exact_rows+=rows;submitted=true;
            }
            if (!submitted)submitted=bake(stream,dirty);
            if (submitted)
            {
                stream<<_done.signal();_inflight=true;_turn=!_turn;
            }
        }
        if (!dirty)return published;
        _previous=settings;_exact_rows=0u;_exact_valid=!reflective;
        if(!reflective) {
            stream<<_direct(_image,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                flags(),_faces,_light_faces/6u,U(settings.model_materials)).dispatch(size);
            return true;
        }
        stream<<_trace_preview(eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,settings.reflectivity,
            flags(),_faces,_light_faces/6u,U(settings.model_materials)).dispatch(_preview_color.size());
        stream<<_resolve(_image,_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
            settings.reflectivity,flags(),_faces,_light_faces/6u,U(settings.model_materials)).dispatch(size);
        return true;
    }
};
