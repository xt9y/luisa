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
        Float det,inv_det,error_scale;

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

    struct Cluster { UInt address; Bool raw; UInt index; };
    struct Vertices { Float3 a, b, c; UInt ia, ib, ic; };
    struct Surface
    {
        Float3 position, normal, geometric;
        Float2 bary;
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
        Buffer<I4> decoded,cluster_descriptors,channel_descriptors;
        Buffer<F4> transform_cache;
        Buffer<float> lod_errors;
        const Buffer<U> *primary_offsets=nullptr;
        const Buffer<I4> *primary_positions=nullptr;
        bool coherent_primary=false;
        bool use_decoded=false,has_lod_errors=false,use_descriptors=false,has_channel_descriptors=false,has_attribute_descriptors=false,has_transform_cache=false;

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
            if(use_decoded)return {index*NANITE_WORDS_PER_CLUSTER,Bool(true),index};
            if (buffers.packed_pages)
            {
                UInt address = page*4u+word(page*4u+1u+local);
                return {address, word(address)==0u,index};
            }
            return {(page+local)*NANITE_WORDS_PER_CLUSTER, Bool(true),index};
        }

        UInt3 channel_header(const Cluster &c,U k) const {
            if(has_attribute_descriptors&&k>=4u){
                UInt at=c.index*6u+3u;
                return make_uint3(channel_descriptors->read(at)[k%4u],channel_descriptors->read(at+1u)[k%4u],
                    channel_descriptors->read(at+2u)[k%4u]-c.address);
            }
            return raw_position(c.address+1u+k*3u);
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
                auto header = channel_header(c,k);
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
                auto header=channel_header(c,k);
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

        PositionChannels position_channels(const Cluster &c,U first=0u) const
        {
            PositionChannels p{make_uint4(0u),make_uint4(0u),make_uint4(0u)};
            if(has_channel_descriptors&&(first==0u||has_attribute_descriptors)){
                UInt at=c.index*(has_attribute_descriptors?6u:3u)+(first/4u)*3u;
                return {channel_descriptors->read(at),channel_descriptors->read(at+1u),channel_descriptors->read(at+2u)};
            }
            if(!use_decoded&&buffers.packed_pages)if_(!c.raw,[&]{
                // Four adjacent channel headers occupy twelve words. Load
                // the overlapping words only once rather than four times.
                UInt start=c.address+1u+first*3u,base=start/4u,shift=start%4u;
                auto a=pool->read(base),b=pool->read(base+1u),d=pool->read(base+2u);
                UInt4 x=a,y=b,z=d;
                if_(shift!=0u,[&]{
                    auto e=pool->read(base+3u);
                    if_(shift==1u,[&]{
                        x=make_uint4(a.y,a.z,a.w,b.x);y=make_uint4(b.y,b.z,b.w,d.x);z=make_uint4(d.y,d.z,d.w,e.x);
                    }).else_([&]{
                        if_(shift==2u,[&]{
                            x=make_uint4(a.z,a.w,b.x,b.y);y=make_uint4(b.z,b.w,d.x,d.y);z=make_uint4(d.z,d.w,e.x,e.y);
                        }).else_([&]{
                            x=make_uint4(a.w,b.x,b.y,b.z);y=make_uint4(b.w,d.x,d.y,d.z);z=make_uint4(d.w,e.x,e.y,e.z);
                        });
                    });
                });
                p.base=make_uint4(x.x,x.w,y.z,z.y);
                p.bits=make_uint4(x.y,y.x,y.w,z.z);
                p.payload=make_uint4(x.z,y.y,z.x,z.w)+c.address;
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

        Vertices receiver_vertices(const Cluster &c,UInt triangle) const {
            if(use_decoded||!primary_offsets)return vertices(c,triangle);
            Vertices v{make_float3(0.f),make_float3(0.f),make_float3(0.f),UInt(0u),UInt(0u),UInt(0u)};
            UInt at=(*primary_offsets)->read(c.index);
            if_(at!=INVALID,[&]{
                UInt indices=(*primary_positions)->read(at+triangle).w;
                v.ia=indices&255u;v.ib=(indices>>8u)&255u;v.ic=(indices>>16u)&255u;
                auto pos=[&](UInt i){auto q=(*primary_positions)->read(at+i);return make_float3(as<float>(q.x),as<float>(q.y),as<float>(q.z));};
                v.a=pos(v.ia);v.b=pos(v.ib);v.c=pos(v.ic);
            }).else_([&]{v=vertices(c,triangle);});
            return v;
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

        void prepare_descriptors(Device &gpu,Stream &stream,nanite_renderer *renderer)
        {
            // Complete resident geometry never relocates under this
            // renderer. Resolve its page/cluster addresses once, without
            // expanding any vertex data or duplicating instance geometry.
            const auto &binding=*renderer->generation->bindings;
            if(!binding.scene->basic_resident_only||!buffers.cluster_capacity)return;
            uint64_t bytes=uint64_t(buffers.cluster_capacity)*sizeof(I4);
            uint64_t budget=nanite_detail::basic_gpu_resident_budget_bytes();
            uint64_t spare=budget?(binding.vis.inventory.total<budget?budget-binding.vis.inventory.total:0u):256u*1048576u;
            if(bytes>std::min<uint64_t>(2u*1048576u,spare/32u))return;
            cluster_descriptors=gpu.create_buffer<I4>(buffers.cluster_capacity);
            auto resolve=gpu.compile<1>([&]{
                UInt index=dispatch_id().x;
                auto record=clusters->read(index),meta=info->read(index);
                UInt4 value=make_uint4(0u);
                if_((meta.x>0u)&(record.x<buffers.page_count),[&]{
                    UInt page=table->read(record.x);
                    if_(page!=INVALID,[&]{
                        auto c=cluster(page,record.y,index);
                        value=make_uint4(c.address,ite(c.raw,1u,0u),meta.x,meta.w);
                    });
                });
                cluster_descriptors->write(index,value);
            });
            stream<<resolve().dispatch(buffers.cluster_capacity)<<synchronize();
            use_descriptors=true;
            uint64_t header_bytes=uint64_t(buffers.cluster_capacity)*3u*sizeof(I4);
            uint64_t header_budget=std::min<uint64_t>(8u*1048576u,spare/16u);
            if(!use_decoded&&buffers.packed_pages&&header_bytes<=header_budget){
                bool attributes=header_bytes*2u<=header_budget;
                U words=attributes?6u:3u;
                channel_descriptors=gpu.create_buffer<I4>(size_t(buffers.cluster_capacity)*words);
                auto headers=gpu.compile<1>([&]{
                    UInt i=dispatch_id().x;auto c=cluster_descriptors->read(i);
                    for(U k=0u;k<words/3u;++k){
                        PositionChannels p{make_uint4(0u),make_uint4(0u),make_uint4(0u)};
                        if_(c.z!=0u,[&]{p=position_channels(Cluster{c.x,c.y!=0u,i},k*4u);});
                        UInt at=i*words+k*3u;
                        channel_descriptors->write(at,p.base);channel_descriptors->write(at+1u,p.bits);channel_descriptors->write(at+2u,p.payload);
                    }
                });
                stream<<headers().dispatch(buffers.cluster_capacity)<<synchronize();
                has_channel_descriptors=true;has_attribute_descriptors=attributes;
            }
        }

        Transform transform(UInt slot) const
        {
            if(has_transform_cache){
                UInt at=slot*6u;
                auto a=transform_cache->read(at),b=transform_cache->read(at+1u),c=transform_cache->read(at+2u);
                auto x=transform_cache->read(at+3u),y=transform_cache->read(at+4u),z=transform_cache->read(at+5u);
                return {a,b,c,x.xyz(),y.xyz(),z.xyz(),x.w,y.w,z.w};
            }
            Float4 a = transforms->read(slot*3u), b = transforms->read(slot*3u+1u), c = transforms->read(slot*3u+2u);
            auto x = make_float3(a.x, b.x, c.x), y = make_float3(a.y, b.y, c.y), z = make_float3(a.z, b.z, c.z);
            Float det=dot(x,cross(y,z));
            return {a,b,c,cross(y,z),cross(z,x),cross(x,y),det,1.f/det,Float(0.f)};
        }

        void prepare_transforms(Device &gpu,Stream &stream){
            size_t slots=transforms.size()/3u;
            if(!slots||slots>INVALID/6u||slots*6u*sizeof(F4)>2u*1048576u)return;
            transform_cache=gpu.create_buffer<F4>(slots*6u);
            auto prepare=gpu.compile<1>([&]{
                UInt i=dispatch_id().x,at=i*6u;auto m=transform(i);
                transform_cache->write(at,m.a);transform_cache->write(at+1u,m.b);transform_cache->write(at+2u,m.c);
                transform_cache->write(at+3u,make_float4(m.x,m.det));transform_cache->write(at+4u,make_float4(m.y,m.inv_det));
                transform_cache->write(at+5u,make_float4(m.z,sqrt(dot(m.a.xyz(),m.a.xyz())+dot(m.b.xyz(),m.b.xyz())+dot(m.c.xyz(),m.c.xyz()))));
            });
            stream<<prepare().dispatch(U(slots))<<synchronize();has_transform_cache=true;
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
                if(use_descriptors) {
                    auto meta=cluster_descriptors->read(index);
                    if_(local<meta.z,[&]{fn(Cluster{meta.x,meta.y!=0u,index},local,meta.w);});
                } else {
                    auto record = clusters->read(index), metadata = info->read(index);
                    if_((record.x < buffers.page_count)&(local < metadata.x), [&] {
                        UInt page = table->read(record.x);
                        if_(page != INVALID, [&] { fn(cluster(page,record.y,index),local,metadata.w); });
                    });
                }
            });
        }

        template<bool ReceiverOnly=false,bool Primary=false,typename F>
        void surface(UInt id,UInt instance,Float3 p,Float3 direction,
            const Buffer<F4> &materials,U material_count,Bool model,Bool need_normal,F fn) const
        {
            triangle(id, instance, [&](const Cluster &c, UInt local, UInt material) {
                auto m=transform(instance);
                Float3 a=make_float3(0.f),e1=make_float3(0.f),e2=make_float3(0.f),g=make_float3(0.f);
                Float area=0.f;
                UInt3 indices=make_uint3(0u);
                auto load_plane=[&]{
                    auto v=Primary?receiver_vertices(c,local):vertices(c,local);
                    indices=make_uint3(v.ia,v.ib,v.ic);
                    a=m.world(v.a);e1=m.vector(v.b-v.a);e2=m.vector(v.c-v.a);
                    g=cross(e1,e2);area=dot(g,g);
                };
                Bool shared=false;
                if constexpr(Primary){
                    if(coherent_primary){
                        shared=warp_active_all_equal(id)&warp_active_all_equal(instance);
                        if_(!shared|warp_is_first_active_lane(),load_plane);
                        if_(shared,[&]{
                            indices=warp_read_first_active_lane(indices);
                            a=warp_read_first_active_lane(a);e1=warp_read_first_active_lane(e1);e2=warp_read_first_active_lane(e2);
                            g=warp_read_first_active_lane(g);area=warp_read_first_active_lane(area);
                        });
                    }else load_plane();
                }else load_plane();
                if_(area > 1e-20f, [&] {
                    Float3 gn=g/sqrt(area),n=gn;
                    // Reconstruct against the actual triangle plane, not
                    // the quantized/interpolated raster depth alone.
                    p=p+gn*dot(a-p,gn);
                    Float lod_error=0.f;
                    if constexpr(!ReceiverOnly) if(has_lod_errors) {
                        Float local_error=lod_errors->read(id/LANES);
                        if_(local_error>0.f,[&]{
                            // Frobenius norm conservatively bounds the
                            // local-to-world displacement, including scale.
                            lod_error=local_error*(has_transform_cache?m.error_scale:
                                sqrt(dot(m.a.xyz(),m.a.xyz())+dot(m.b.xyz(),m.b.xyz())+dot(m.c.xyz(),m.c.xyz())));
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
                        auto load_flags=[&]{auto f=channel3(c,7u,indices.x,indices.y,indices.z);flags=f.x&f.y&f.z;};
                        if constexpr(Primary){
                            if(coherent_primary){
                                if_(!shared|warp_is_first_active_lane(),load_flags);
                                if_(shared,[&]{flags=warp_read_first_active_lane(flags);});
                            }else load_flags();
                        }else load_flags();
                    });
                    textured=textured&((flags&2u)!=0u);
                    Bool normals=need_normal&((flags&1u)!=0u);
                    if_(normals|textured,[&]{
                        Float inv_area=1.f/area;
                        Float u=clamp(dot(cross(p-a,e2),g)*inv_area,0.f,1.f);
                        Float w=clamp(dot(cross(e1,p-a),g)*inv_area,0.f,1.f-u);
                        bary=make_float2(u,w);
                        if_(normals,[&]{
                            Float3 na=make_float3(0.f),nb=make_float3(0.f),nc=make_float3(0.f);
                            auto load_normals=[&]{
                                auto bits=channel3(c,4u,indices.x,indices.y,indices.z);
                                na=normal(bits.x);nb=normal(bits.y);nc=normal(bits.z);
                            };
                            if constexpr(Primary){
                                if(coherent_primary){
                                    if_(!shared|warp_is_first_active_lane(),load_normals);
                                    if_(shared,[&]{na=warp_read_first_active_lane(na);nb=warp_read_first_active_lane(nb);nc=warp_read_first_active_lane(nc);});
                                }else load_normals();
                            }else load_normals();
                            auto local_n=na*(1.f-u-w)+nb*u+nc*w;
                            n=safe_normal(m.normal(local_n),gn);
                            if_(dot(n,gn)<0.f,[&]{n=-n;});
                        });
                    });
                    if_(dot(gn,direction)>0.f,[&]{gn=-gn;n=-n;});
                    fn(Surface{p,n,gn,bary,c,indices,mat,id,instance,textured,lod_error});
                });
            });
        }

        template<bool ReceiverOnly=false,bool Coherent=false,typename F>
        void primary(UInt2 xy,Float3 eye,Float3 forward,Float3 right,Float3 up,
            const Buffer<F4> &materials,U material_count,Bool model,Bool need_normal,F fn) const
        {
            auto q=visibility(xy);
            UInt id=q.x,instance=q.z;
            Float z=as<float>(q.y);
            if_((id != INVALID)&(instance != INVALID)&finite(z)&(z>0.f)&(z<1e29f), [&] {
                auto uv = (make_float2(cast<float>(xy.x), cast<float>(xy.y))+.5f)/make_float2(float(buffers.width), float(buffers.height));
                Float3 view_ray = forward+(2.f*uv.x-1.f)*right+(1.f-2.f*uv.y)*up;
                auto d = normalize(view_ray);
                auto p = eye+view_ray*z;
                surface<ReceiverOnly,Coherent>(id,instance,p,d,materials,material_count,model,need_normal,[&](const Surface &s){fn(s,d,z);});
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
    // Conservative, camera-independent index of the exact BLAS groups.
    // The tile mask is a broad phase only; no light visibility is stored.
    // A complete, non-duplicating hierarchy in the sun's orthographic
    // projection. One leaf per original triangle group, not one reference
    // per overlapped tile. All coordinates are conservatively quantized.
    // Camera-independent front-layer bins. Every resident source triangle
    // is conservatively projected into the light's image. A whole-cell
    // covering triangle provides a depth cap: triangles behind that cap
    // cannot block any receiver in front of it. Unlike the old group grid,
    // these lists contain actual clipped triangle candidates, not AABBs
    // for every hidden layer of the scene.
    struct SunAtlas
    {
        static constexpr U SIDE=1024u, SUB=4u, ROOTS=SIDE*SIDE, GROUP=8u, MAX_REFS=96u;
        static_assert(LANES%GROUP==0u&&LANES/GROUP<=16u);
        static constexpr U INCOMPLETE=0x80000000u,CAPPED=0x40000000u,REFINED=0x20000000u,
            GROUPED=0x10000000u,WINNER=0x08000000u,SHARED=0x04000000u,DEPTH_INDEX=0x02000000u,
            COUNT_MASK=0x7ffu,HEAD_SHIFT=11u,MAX_GROUPS=COUNT_MASK-1u,BLOCK=8u;
        struct Projected { double x[3],y[3],z[3],guard,depth_guard; bool conditioned=true; };
        struct Cell {
            float upper=INFINITY,lower=INFINITY,omitted_same=INFINITY,omitted_other=INFINITY;
            U winner=INVALID,slot=INVALID,front=0u,full=0u,cursor=0u,tail_cursor=0u;
            U groups=0u,last_group=INVALID,last_slot=INVALID,sub=INVALID;
            bool selected=false,all=false,grouped=false,depth_index=false;
        };
        Buffer<I4> cells;
        Buffer<U> refs;
        Buffer<luisa::uint2> pairs;
        Buffer<U> equation_offsets;
        Buffer<F4> equations;
        std::vector<luisa::uint2> pair_keys;
        mutable std::vector<U> hot_pairs;
        U equation_capacity=0u;
        mutable U equation_pairs=0u,equation_groups=0u,depth_indexed_cells=0u;
        Buffer<F4> rays;
        nanite_renderer *renderer=nullptr;
        U slots=0u,capacity=0u,stride=2u,pair_count=0u;
        bool footprint_refs=false;
        mutable U full_cells=0u,capped_cells=0u,incomplete_cells=0u,front_refs=0u,
            refined_cells=0u,grouped_cells=0u,root_incomplete=0u,child_incomplete=0u;
        UInt2 identity(UInt key) const {
            if(pair_count){auto p=pairs->read(key/LANES);return make_uint2(p.x*LANES+key%LANES,p.y);}
            return make_uint2(key/slots,key%slots);
        }
        UInt2 ref(UInt base,UInt index) const {
            UInt at=base+index*stride;
            if(stride==1u)return identity(reference_key(refs->read(at)));
            return make_uint2(refs->read(at),refs->read(at+1u));
        }
        UInt reference_key(UInt word) const { return footprint_refs?word&0x00ffffffu:word; }
        UInt footprint_bit(UInt cell) const {
            UInt child=cell/ROOTS;
            return 1u<<((child%SUB)+4u*(child/SUB/2u));
        }
        // A 4x2 conservative footprint fits in spare bits of every dense
        // ordinary reference. Reject before fetching instance/geometry data.
        static U footprint(const Projected &t,U cell) {
            double x=cell%SIDE,y=cell/SIDE,g=t.guard*2.+.0001;
            double lx=std::min({t.x[0],t.x[1],t.x[2]})-g-x;
            double hx=std::max({t.x[0],t.x[1],t.x[2]})+g-x;
            double ly=std::min({t.y[0],t.y[1],t.y[2]})-g-y;
            double hy=std::max({t.y[0],t.y[1],t.y[2]})+g-y;
            U x0=U(std::clamp(std::floor(lx*4.),0.,3.)),x1=U(std::clamp(std::floor(hx*4.),0.,3.));
            U y0=U(std::clamp(std::floor(ly*2.),0.,1.)),y1=U(std::clamp(std::floor(hy*2.),0.,1.));
            U mask=0u;
            for(U j=y0;j<=y1;++j)for(U i=x0;i<=x1;++i)mask|=1u<<(j*4u+i);
            return mask?mask:255u;
        }
        static bool pair_less(luisa::uint2 a,luisa::uint2 b){return a.x<b.x||(a.x==b.x&&a.y<b.y);}
        U pair_index(U cluster,U slot) const {
            auto key=luisa::make_uint2(cluster,slot);
            auto it=std::lower_bound(pair_keys.begin(),pair_keys.end(),key,pair_less);
            return it!=pair_keys.end()&&it->x==cluster&&it->y==slot?U(it-pair_keys.begin()):INVALID;
        }
        UInt encode(UInt id,UInt slot) const {
            if(!pair_count)return id*slots+slot;
            UInt lo=0u,hi=pair_count,cluster=id/LANES;
            loop([&]{
                if_(lo>=hi,[&]{break_();});
                UInt mid=lo+(hi-lo)/2u;auto p=pairs->read(mid);
                if_((p.x<cluster)|((p.x==cluster)&(p.y<slot)),[&]{lo=mid+1u;}).else_([&]{hi=mid;});
            });
            UInt key=INVALID;
            if_(lo<pair_count,[&]{auto p=pairs->read(lo);if_((p.x==cluster)&(p.y==slot),[&]{key=lo*LANES+id%LANES;});});
            return key;
        }
        UInt4 entry(UInt cell) const {
            UInt4 e=cells->read(cell&(ROOTS-1u));
            if_((e.y&REFINED)!=0u,[&]{
                UInt at=e.x+(cell/ROOTS)*4u;
                e=make_uint4(refs->read(at),refs->read(at+1u),refs->read(at+2u),refs->read(at+3u));
            });
            return e;
        }
        // Each selected eight-triangle group occupies one compact block.
        // The pair directory stores a 16-bit group mask and 16-bit base.
        UInt equation_address(UInt layout,UInt local) const {
            UInt group=local/GROUP,bit=1u<<group,mask=layout&65535u;
            return ite((layout!=INVALID)&((mask&bit)!=0u),
                ((layout>>16u)+popcount(mask&(bit-1u)))*GROUP*4u+(local%GROUP)*4u,UInt(INVALID));
        }
        bool enabled() const { return capacity!=0u; }
        static double project(F3 a,F3 b) {return double(a.x)*b.x+double(a.y)*b.y+double(a.z)*b.z;}
        static double extent(F3 axis,F3 half) {
            return std::abs(double(axis.x))*half.x+std::abs(double(axis.y))*half.y+std::abs(double(axis.z))*half.z;
        }
        // Sample the signed edge extrema over a square, with a guard for
        // projection and receiver arithmetic. Reject only a separating
        // edge. For coverage all three edges must contain the entire tile.
        template<class F>static void visit(const Projected &t,F fn,U side=SIDE) {
            double x0=std::min({t.x[0],t.x[1],t.x[2]}),x1=std::max({t.x[0],t.x[1],t.x[2]});
            double y0=std::min({t.y[0],t.y[1],t.y[2]}),y1=std::max({t.y[0],t.y[1],t.y[2]});
            if(x1+t.guard<0.||y1+t.guard<0.||x0-t.guard>side||y0-t.guard>side)return;
            U lx=U(std::clamp(std::floor(x0-t.guard),0.,double(side-1u))),hx=U(std::clamp(std::floor(x1+t.guard),0.,double(side-1u)));
            U ly=U(std::clamp(std::floor(y0-t.guard),0.,double(side-1u))),hy=U(std::clamp(std::floor(y1+t.guard),0.,double(side-1u)));
            double dx=t.x[1]-t.x[0],dy=t.y[1]-t.y[0],ex=t.x[2]-t.x[0],ey=t.y[2]-t.y[0];
            double area=dx*ey-dy*ex,sign=area<0.?-1.:1.;
            double global_lo=std::min({t.z[0],t.z[1],t.z[2]})-t.depth_guard;
            double global_hi=std::max({t.z[0],t.z[1],t.z[2]})+t.depth_guard;
            // Near edge-on triangles may still block a ray at a shared
            // edge. Keep their conservative AABB but never certify coverage.
            bool plane=std::abs(area)>1e-9;
            double a[3]{},b[3]{},c[3]{},e[3]{};
            if(plane)for(U i=0;i<3u;++i){
                U j=(i+1u)%3u;double vx=t.x[j]-t.x[i],vy=t.y[j]-t.y[i];
                double len=std::hypot(vx,vy);
                if(len<1e-12){plane=false;break;}
                a[i]=-vy*sign/len;b[i]=vx*sign/len;c[i]=-a[i]*t.x[i]-b[i]*t.y[i];
                e[i]=.5*(std::abs(a[i])+std::abs(b[i]));
            }
            double zx=0.,zy=0.,zmargin=0.;
            if(plane){
                zx=((t.z[1]-t.z[0])*ey-(t.z[2]-t.z[0])*dy)/area;
                zy=(dx*(t.z[2]-t.z[0])-ex*(t.z[1]-t.z[0]))/area;
                zmargin=(.5+t.guard)*(std::abs(zx)+std::abs(zy))+t.depth_guard;
                if(!std::isfinite(zmargin))plane=false;
            }
            for(U y=ly;y<=hy;++y)for(U x=lx;x<=hx;++x){
                bool overlap=true,cover=plane;
                double cx=double(x)+.5,cy=double(y)+.5;
                if(plane)for(U k=0;k<3u;++k){
                    double v=a[k]*cx+b[k]*cy+c[k];
                    overlap&=v+e[k]>=-t.guard;
                    cover&=v-e[k]>t.guard;
                }
                if(!overlap)continue;
                double lo=global_lo,hi=global_hi;
                if(plane){double z=t.z[0]+zx*(cx-t.x[0])+zy*(cy-t.y[0]);
                    lo=std::max(lo,z-zmargin);hi=std::min(hi,z+zmargin);}
                fn(y*side+x,std::nextafter(float(lo),-INFINITY),std::nextafter(float(hi),INFINITY),cover);
            }
        }
        static std::array<F4,4> equation(const Projected &t) {
            std::array<F4,4> out{};
            if(!t.conditioned)return out;
            double dx=t.x[1]-t.x[0],dy=t.y[1]-t.y[0],ex=t.x[2]-t.x[0],ey=t.y[2]-t.y[0];
            double area=dx*ey-dy*ex,sign=area<0.?-1.:1.;
            if(std::abs(area)<1e-8||!std::isfinite(area))return out;
            double guard=t.guard*12.+.001;
            for(U k=0u;k<3u;++k){U j=(k+1u)%3u;
                double x=t.x[j]-t.x[k],y=t.y[j]-t.y[k],len=std::hypot(x,y);
                if(len<guard*2.)return {};
                double a=-y*sign/len,b=x*sign/len,c=-a*t.x[k]-b*t.y[k];
                double err=guard+4e-6*(std::abs(a)*SIDE+std::abs(b)*SIDE+std::abs(c));
                if(!std::isfinite(err)||err>1e10)return {};
                out[k]=luisa::make_float4(float(a),float(b),float(c),std::nextafter(float(err),INFINITY));
            }
            double zx=((t.z[1]-t.z[0])*ey-(t.z[2]-t.z[0])*dy)/area;
            double zy=(dx*(t.z[2]-t.z[0])-ex*(t.z[1]-t.z[0]))/area;
            double z0=t.z[0]-zx*t.x[0]-zy*t.y[0];
            double error=t.depth_guard*12.+guard*(std::abs(zx)+std::abs(zy))+
                4e-6*(std::abs(zx)*SIDE+std::abs(zy)*SIDE+std::abs(z0));
            if(!std::isfinite(error)||error>1e10||!std::isfinite(z0)||std::abs(zx)>1e8||std::abs(zy)>1e8)return {};
            out[3]=luisa::make_float4(float(zx),float(zy),float(z0),std::nextafter(float(error),INFINITY));
            return out;
        }
        U build(Stream &stream,F3 probe,F3 half,F3 f,F3 r,F3 u) const
        {
            if(!enabled())return 0u;
            const auto &binding=*renderer->generation->bindings;
            const auto &scene=*binding.scene;
            double ex=std::max(.001,extent(r,half)*1.01),ey=std::max(.001,extent(u,half)*1.01);
            auto enumerate=[&](auto fn){
                U cached_page=INVALID,cached_cluster=INVALID;
                uint64_t visits=0u;
                std::vector<U> words;
                std::array<F3,LANES> positions{};
                for(const auto &d:scene.basic_draws){
                    if(d.cluster_level||d.instances.empty())continue;
                    for(U k=0;k<d.cluster_count;++k){
                        U count=scene.cluster_information(d,k).x;if(!count)continue;if(count>LANES)return false;
                        auto rec=scene.cluster_record(d,k);
                        if(cached_page!=rec.x){auto decoded=nanite_detail::decode_geometry_page(scene.pages[rec.x],true);
                            words.resize(decoded.size()*4u);std::memcpy(words.data(),decoded.data(),words.size()*sizeof(U));
                            cached_page=rec.x;cached_cluster=INVALID;}
                        if(cached_cluster!=rec.y){for(U i=0;i<LANES;++i)positions[i]=f3(
                            std::bit_cast<float>(nanite_packed::decode_channel(words,rec.y,0u,i)),
                            std::bit_cast<float>(nanite_packed::decode_channel(words,rec.y,1u,i)),
                            std::bit_cast<float>(nanite_packed::decode_channel(words,rec.y,2u,i)));cached_cluster=rec.y;}
                        std::array<U,LANES> indices{};
                        for(U t=0;t<count;++t)indices[t]=nanite_packed::decode_channel(words,rec.y,3u,t);
                        for(U logical:d.instances){
                            U slot=binding.vis.physical_instance_slot(logical);if(slot>=slots)return false;
                            U identity=d.first_cluster+k;
                            if(pair_count){identity=pair_index(identity,slot);if(identity==INVALID)return false;}
                            auto a=scene.instance_transform(logical,0u),b=scene.instance_transform(logical,1u),c=scene.instance_transform(logical,2u);
                            auto ax=f3(a.x,b.x,c.x),ay=f3(a.y,b.y,c.y),az=f3(a.z,b.z,c.z);
                            double determinant=project(ax,cross_cpu(ay,az));
                            double scale=std::sqrt(project(ax,ax)*project(ay,ay)*project(az,az));
                            if(!std::isfinite(determinant)||std::abs(determinant)<=1e-20||std::abs(determinant)<1e-7*scale)return false;
                            double sa=project(ax,ax),sb=project(ay,ay),sc=project(az,az);
                            bool conditioned=std::abs(determinant)>.5*scale&&std::max({sa,sb,sc})<16.*std::min({sa,sb,sc});
                            std::array<double,LANES> x{},y{},z{},error{};
                            for(U i=0;i<LANES;++i){
                                auto p=positions[i];
                                // Bound cancellation in affine rows as well as
                                // world-to-light projection. CPU doubles keep
                                // the bounds conservative relative to GPU FP32.
                                double wx=project(xyz(a),p)+a.w,wy=project(xyz(b),p)+b.w,wz=project(xyz(c),p)+c.w;
                                auto magnitude=[&](F4 row){return std::abs(double(row.x)*p.x)+std::abs(double(row.y)*p.y)+std::abs(double(row.z)*p.z)+std::abs(row.w);};
                                error[i]=8e-6*std::max({1.,magnitude(a),magnitude(b),magnitude(c),std::abs(double(probe.x)),std::abs(double(probe.y)),std::abs(double(probe.z)),ex,ey});
                                wx-=probe.x;wy-=probe.y;wz-=probe.z;
                                auto dot=[&](F3 q){return wx*q.x+wy*q.y+wz*q.z;};
                                x[i]=(dot(r)/ex*.5+.5)*SIDE;y[i]=(-dot(u)/ey*.5+.5)*SIDE;z[i]=dot(f);
                            }
                            for(U t=0;t<count;++t){U v=indices[t],i=v&255u,j=(v>>8u)&255u,l=(v>>16u)&255u;
                                if(i>=LANES||j>=LANES||l>=LANES)return false;
                                double guard=std::max({error[i],error[j],error[l]});
                                Projected tri{{x[i],x[j],x[l]},{y[i],y[j],y[l]},{z[i],z[j],z[l]},
                                    std::max(1e-5,guard*SIDE/std::min(ex,ey)),guard*3.,conditioned};
                                if(!std::isfinite(tri.x[0]+tri.x[1]+tri.x[2]+tri.y[0]+tri.y[1]+tri.y[2]+tri.z[0]+tri.z[1]+tri.z[2]+tri.guard+tri.depth_guard))return false;
                                double w=std::min(double(SIDE),std::max({tri.x[0],tri.x[1],tri.x[2]})-std::min({tri.x[0],tri.x[1],tri.x[2]})+2.*tri.guard+2.);
                                double h=std::min(double(SIDE),std::max({tri.y[0],tri.y[1],tri.y[2]})-std::min({tri.y[0],tri.y[1],tri.y[2]})+2.*tri.guard+2.);
                                visits+=uint64_t(std::ceil(w)*std::ceil(h));if(visits>180000000ull)return false;
                                fn(tri,identity*LANES+t,slot);
                            }
                        }
                    }
                }return true;
            };
            std::vector<Cell> work(ROOTS);
            auto bounds=[](Cell &c,U id,U slot,float lo,float hi,bool cover){
                c.lower=std::min(c.lower,lo);
                if(cover&&hi<c.upper){c.upper=hi;c.winner=id;c.slot=slot;}
            };
            auto count=[](Cell &c,U id,U slot,float lo){
                if(id==c.winner&&slot==c.slot)return;
                if(c.full<=MAX_REFS)++c.full;
                if(lo<=c.upper){
                    if(c.front<=MAX_REFS)++c.front;
                    U group=id/GROUP*GROUP;
                    if(group!=c.last_group||slot!=c.last_slot){
                        c.last_group=group;c.last_slot=slot;
                        if(c.groups<=MAX_GROUPS)++c.groups;
                    }
                }
                else if(slot==c.slot)c.omitted_same=std::min(c.omitted_same,lo);
                else c.omitted_other=std::min(c.omitted_other,lo);
            };
            if(!enumerate([&](const Projected &tri,U id,U slot){visit(tri,[&](U i,float lo,float hi,bool cover){
                bounds(work[i],id,slot,lo,hi,cover);
            });}))return 0u;
            if(!enumerate([&](const Projected &tri,U id,U slot){visit(tri,[&](U i,float lo,float,bool){
                count(work[i],id,slot,lo);
            });}))return 0u;

            // Reserve room for difficult cells before spending the arena on
            // optional hidden-depth candidates. All offsets are word offsets.
            size_t used=0u;
            auto full=[](const Cell &c){return c.full==c.front&&c.omitted_same==INFINITY&&c.omitted_other==INFINITY;};
            auto front_cost=[&](const Cell &c){
                return c.front>MAX_REFS?size_t(-1):size_t(c.front+U(c.winner!=INVALID))*stride+(full(c)?0u:2u);
            };
            auto group_cost=[&](const Cell &c){
                U n=c.groups+U(c.winner!=INVALID);
                if(c.groups>MAX_GROUPS||n>COUNT_MASK)return size_t(-1);
                return size_t(n)*(stride+2u)+size_t((n+BLOCK-1u)/BLOCK)*2u+(full(c)?0u:2u);
            };
            auto choice=[&](const Cell &c){return std::min(front_cost(c),group_cost(c));};
            auto allocate_front=[&](U first,U end,size_t limit){
                std::vector<std::pair<size_t,U>> candidates;
                candidates.reserve(end-first);
                for(U i=first;i<end;++i){auto &c=work[i];if(c.selected||c.sub!=INVALID)continue;
                    size_t n=choice(c);if(n==size_t(-1))continue;
                    if(!n){c.selected=c.all=true;continue;}
                    candidates.emplace_back(n,i);
                }
                std::sort(candidates.begin(),candidates.end());
                for(auto [n,i]:candidates){auto &c=work[i];
                    if(n>limit-used)break;
                    c.selected=true;c.all=full(c);c.grouped=group_cost(c)<front_cost(c);used+=n;
                }
            };
            size_t required=0u;bool dense=false;
            for(auto &c:work){auto n=choice(c);if(n==size_t(-1))dense=true;else required+=n;}
            size_t root_limit=(dense||required>capacity)?size_t(capacity)*7u/8u:capacity;
            allocate_front(0u,ROOTS,root_limit);

            // Sparse four-by-four microgrids, stored in the same fixed
            // arena. Hard-list-limit roots take precedence over roots
            // that merely lost the allocation race.
            U children=0u;
            U refine_limit=U(std::min<size_t>(16384u,(capacity-used)/(SUB*SUB*4u*4u)));
            for(U pass=0u;pass<2u;++pass)for(U i=0u;i<ROOTS&&children/(SUB*SUB)<refine_limit;++i){
                auto &c=work[i];if(c.selected||c.sub!=INVALID||(pass==0u)!=(c.front>MAX_REFS))continue;
                c.sub=children;children+=SUB*SUB;
            }
            work.resize(ROOTS+children);
            used+=size_t(children)*4u;
            auto visit_in_root=[&](const Projected &tri,U i,auto fn){
                Projected fine=tri;
                for(U k=0;k<3u;++k){fine.x[k]=(tri.x[k]-double(i%SIDE))*SUB;fine.y[k]=(tri.y[k]-double(i/SIDE))*SUB;}
                fine.guard*=SUB;
                visit(fine,fn,SUB);
            };
            auto visit_fine=[&](const Projected &tri,U i,auto fn){
                if(work[i].sub==INVALID)return;
                visit_in_root(tri,i,[&](U j,float lo,float hi,bool cover){fn(ROOTS+work[i].sub+j,lo,hi,cover);});
            };
            auto visit_children=[&](const Projected &tri,auto fn){
                visit(tri,[&](U i,float,float,bool){visit_fine(tri,i,fn);});
            };
            if(children){
                if(!enumerate([&](const Projected &tri,U id,U slot){visit_children(tri,[&](U i,float lo,float hi,bool cover){
                    bounds(work[i],id,slot,lo,hi,cover);
                });}))return 0u;
                if(!enumerate([&](const Projected &tri,U id,U slot){visit_children(tri,[&](U i,float lo,float,bool){
                    count(work[i],id,slot,lo);
                });}))return 0u;
            }
            allocate_front(ROOTS,U(work.size()),capacity);
            allocate_front(0u,ROOTS,capacity);
            // Upgrade full-depth lists only after all useful local coverage.
            std::array<std::vector<U>,MAX_REFS+1u> upgrades;
            for(U i=0u;i<work.size();++i){auto &c=work[i];
                if(c.selected&&!c.grouped&&!c.all&&c.full<=MAX_REFS&&c.full>c.front)upgrades[c.full-c.front].push_back(i);
            }
            for(U extra=1u;extra<=MAX_REFS;++extra)for(U i:upgrades[extra]){
                size_t added=size_t(extra)*stride;
                if(used-2u+added>capacity)continue;
                work[i].all=true;used=used-2u+added;
            }
            // Optional depth blocks consume only arena words left after
            // complete coverage, full-depth upgrades and incomplete winners.
            size_t reserve_winners=0u;
            for(const auto &c:work)if(!c.selected&&c.sub==INVALID&&c.winner!=INVALID)reserve_winners+=stride;
            size_t depth_room=capacity-used;
            depth_room-=std::min(depth_room,reserve_winners);
            std::array<std::vector<U>,MAX_REFS+2u> depth_candidates;
            for(U i=0u;i<work.size();++i){auto &c=work[i];
                U n=(c.all?c.full:c.front)+U(c.winner!=INVALID);
                if(c.selected&&!c.grouped&&n>=BLOCK&&n<=MAX_REFS+1u)depth_candidates[n].push_back(i);
            }
            depth_indexed_cells=0u;
            for(U n=MAX_REFS+1u;n>=BLOCK;--n)for(U i:depth_candidates[n]){
                size_t words=(n+BLOCK-1u)/BLOCK;
                if(words>depth_room)continue;
                depth_room-=words;used+=words;work[i].depth_index=true;++depth_indexed_cells;
            }
            std::vector<I4> directory(work.size());
            std::vector<U> data(size_t(children)*4u);
            data.reserve(capacity);
            auto put=[&](U at,U id,U slot,U footprint=255u){
                if(stride==1u)data[at]=pair_count?(id|(footprint_refs?footprint<<24u:0u)):U(uint64_t(id)*slots+slot);
                else {data[at]=id;data[at+1u]=slot;}
            };
            for(U i=0u;i<work.size();++i){auto &c=work[i];auto &d=directory[i];
                d=luisa::make_uint4(0u,INCOMPLETE,std::bit_cast<U>(c.upper),std::bit_cast<U>(c.lower));
                if(c.sub!=INVALID){d.x=c.sub*4u;d.y=REFINED;continue;}
                bool winner=c.winner!=INVALID;
                if(!c.selected)continue;
                U n=(c.grouped?c.groups:(c.all?c.full:c.front))+U(winner);
                U head=c.grouped?n:c.front+U(winner);
                d.x=U(data.size());d.y=n|(head<<HEAD_SHIFT)|(c.all?0u:CAPPED)|(c.grouped?GROUPED:0u)|(c.grouped&&i<ROOTS?SHARED:0u)|(winner?WINNER:0u)|(c.depth_index?DEPTH_INDEX:0u);
                U step=stride+(c.grouped?2u:0u);
                data.resize(data.size()+size_t(n)*step+(c.all?0u:2u)+(c.grouped?size_t((n+BLOCK-1u)/BLOCK)*2u:0u)+(c.depth_index?(n+BLOCK-1u)/BLOCK:0u));
                if(winner){put(d.x+c.cursor++*step,c.winner,c.slot);
                    if(c.grouped){data[d.x+stride]=0xffff0001u;data[d.x+stride+1u]=std::bit_cast<U>(c.lower);}
                }
                if(!c.all){data[d.x+n*step]=std::bit_cast<U>(c.omitted_same);data[d.x+n*step+1u]=std::bit_cast<U>(c.omitted_other);}
                c.last_group=c.last_slot=INVALID;
            }
            for(U i=0u;i<work.size();++i){auto &c=work[i];auto &d=directory[i];
                if((d.y&INCOMPLETE)&&c.winner!=INVALID&&data.size()+stride<=capacity){
                    d.x=U(data.size());d.y=INCOMPLETE|WINNER|1u;data.resize(data.size()+stride);put(d.x,c.winner,c.slot);
                }
            }
            hot_pairs.assign(pair_count,0u);
            std::vector<U> group_heat(equation_capacity?size_t(pair_count)*(LANES/GROUP):0u,0u);
            // Temporary lower bounds are kept only during baking, not in
            // the GPU arena. Sorting preserves the covering winner and
            // front/tail split required by the existing certificates.
            std::vector<float> lowers(data.size(),INFINITY);
            for(U i=0u;i<work.size();++i)if(work[i].selected&&!work[i].grouped&&work[i].winner!=INVALID)
                lowers[directory[i].x]=work[i].lower;
            auto fill=[&](U i,U id,U slot,float lo,const Projected &tri){
                auto &c=work[i];auto &d=directory[i];
                bool winner=id==c.winner&&slot==c.slot;
                bool front=lo<=c.upper;
                if(pair_count&&(front||!c.selected||(c.all&&!c.grouped))){
                    // Every ordinary front reference participates. Long
                    // lists cost more per receiver than a one-triangle
                    // certificate; hidden tails carry less weight.
                    U weight=!c.selected?8u:(winner?1u:(front?2u+std::min(c.front,32u):1u));
                    auto &score=hot_pairs[id/LANES];score+=std::min(weight,INVALID-score);
                    if(!group_heat.empty()&&c.selected){
                        auto &heat=group_heat[id/GROUP];heat+=std::min(weight,INVALID-heat);
                    }
                }
                if(!c.selected)return;
                U head=(d.y>>HEAD_SHIFT)&COUNT_MASK;
                if(c.grouped){
                    if(lo>c.upper||(id==c.winner&&slot==c.slot))return;
                    U group=id/GROUP*GROUP;
                    if(group!=c.last_group||slot!=c.last_slot){
                        c.last_group=group;c.last_slot=slot;
                        if(c.cursor<head){
                            U at=d.x+c.cursor++*(stride+2u);put(at,group,slot);
                            data[at+stride]=0u;data[at+stride+1u]=std::bit_cast<U>(INFINITY);
                        }else {c.tail_cursor=1u;return;}
                    }
                    if(c.tail_cursor)return;
                    if(c.cursor>U(c.winner!=INVALID)){
                        U at=d.x+(c.cursor-1u)*(stride+2u)+stride;
                        U child_mask=0xffffu;
                        if(i<ROOTS){child_mask=0u;visit_in_root(tri,i,[&](U j,float,float,bool){child_mask|=1u<<j;});if(!child_mask)child_mask=0xffffu;}
                        data[at]|=(1u<<(id%GROUP))|(child_mask<<16u);
                        data[at+1u]=std::bit_cast<U>(std::min(lo,std::bit_cast<float>(data[at+1u])));
                    }
                }else if(id!=c.winner||slot!=c.slot){
                    U mask=footprint_refs&&i<ROOTS?footprint(tri,i):255u;
                    if(lo<=c.upper){if(c.cursor<head){U at=d.x+c.cursor++*stride;put(at,id,slot,mask);lowers[at]=lo;}}
                    else if(c.all&&head+c.tail_cursor<(d.y&COUNT_MASK)){
                        U at=d.x+(head+c.tail_cursor++)*stride;put(at,id,slot,mask);lowers[at]=lo;
                    }
                }
            };
            if(!enumerate([&](const Projected &tri,U id,U slot){
                visit(tri,[&](U i,float lo,float,bool){
                    fill(i,id,slot,lo,tri);
                    if(children)visit_fine(tri,i,[&](U j,float fine_lo,float,bool){fill(j,id,slot,fine_lo,tri);});
                });
            }))return 0u;
            for(U i=0u;i<work.size();++i){auto &c=work[i];auto &e=directory[i];
                if(!c.selected)continue;
                U n=e.y&COUNT_MASK,first=U(c.winner!=INVALID);
                if(!c.grouped){
                    if(c.cursor!=((e.y>>HEAD_SHIFT)&COUNT_MASK)||c.cursor+c.tail_cursor!=n)continue;
                    struct RefDepth {U a,b;float lo;};
                    std::array<RefDepth,MAX_REFS+1u> sorted{};
                    for(U k=0u;k<n;++k){U at=e.x+k*stride;
                        sorted[k]={data[at],stride==2u?data[at+1u]:0u,lowers[at]};}
                    U head=(e.y>>HEAD_SHIFT)&COUNT_MASK;
                    auto less=[](auto a,auto b){return a.lo<b.lo;};
                    std::stable_sort(sorted.begin()+first,sorted.begin()+head,less);
                    std::stable_sort(sorted.begin()+head,sorted.begin()+n,less);
                    for(U k=first;k<n;++k){U at=e.x+k*stride;data[at]=sorted[k].a;if(stride==2u)data[at+1u]=sorted[k].b;}
                    if(c.depth_index){
                        U base=e.x+n*stride+(c.all?0u:2u);
                        for(U k=0u;k<n;k+=BLOCK){float lo=INFINITY;
                            for(U j=k;j<std::min(n,k+BLOCK);++j)lo=std::min(lo,sorted[j].lo);
                            data[base+k/BLOCK]=std::bit_cast<U>(lo);
                        }
                    }
                    continue;
                }
                U step=stride+2u;
                // Keep the certified covering triangle first; order the
                // rest by shared footprint so nearby child masks cohere.
                std::vector<std::array<U,4>> records;records.reserve(n-first);
                for(U k=first;k<n;++k){std::array<U,4> r{};std::copy_n(data.begin()+e.x+k*step,step,r.begin());records.push_back(r);}
                std::stable_sort(records.begin(),records.end(),[&](auto a,auto b){
                    return (a[stride]>>16u)<(b[stride]>>16u);
                });
                for(U k=first;k<n;++k)std::copy_n(records[k-first].begin(),step,data.begin()+e.x+k*step);
                U blocks=e.x+n*step+(c.all?0u:2u);
                for(U k=0u;k<n;k+=BLOCK){float lower=INFINITY;U mask=0u;
                    for(U j=k;j<std::min(n,k+BLOCK);++j){U at=e.x+j*step+stride;
                        mask|=data[at]>>16u;lower=std::min(lower,std::bit_cast<float>(data[at+1u]));}
                    data[blocks+(k/BLOCK)*2u]=mask;data[blocks+(k/BLOCK)*2u+1u]=std::bit_cast<U>(lower);
                }
            }
            full_cells=capped_cells=incomplete_cells=refined_cells=grouped_cells=root_incomplete=child_incomplete=0u;
            for(U i=0u;i<work.size();++i){
                auto &c=work[i];auto &e=directory[i];
                if(c.selected&&(c.cursor!=((e.y>>HEAD_SHIFT)&COUNT_MASK)||c.cursor+c.tail_cursor!=(e.y&COUNT_MASK)))e.y=INCOMPLETE;
                if(e.y&REFINED)++refined_cells;
                else if(e.y&INCOMPLETE){++incomplete_cells;if(i<ROOTS)++root_incomplete;else ++child_incomplete;}
                else if(e.y&CAPPED)++capped_cells;
                else {++full_cells;if(e.y&GROUPED)++grouped_cells;}
                if(i>=ROOTS){U at=(i-ROOTS)*4u;data[at]=e.x;data[at+1u]=e.y;data[at+2u]=e.z;data[at+3u]=e.w;}
            }
            if(data.size()>capacity)return 0u;
            equation_pairs=equation_groups=0u;
            if(equation_capacity){
                std::vector<U> order;order.reserve(group_heat.size());
                for(U i=0u;i<group_heat.size();++i)if(group_heat[i])order.push_back(i);
                auto hotter=[&](U a,U b){return group_heat[a]>group_heat[b]||(group_heat[a]==group_heat[b]&&a<b);};
                size_t limit=std::min<size_t>({order.size(),equation_capacity/GROUP,65534u});
                if(limit<order.size()){std::nth_element(order.begin(),order.begin()+limit,order.end(),hotter);order.resize(limit);}
                std::sort(order.begin(),order.end());
                std::vector<U> offsets(pair_count,INVALID);
                std::vector<F4> values(order.size()*GROUP*4u);
                for(U i=0u;i<order.size();++i){
                    U pair=order[i]/(LANES/GROUP),group=order[i]%(LANES/GROUP);
                    if(offsets[pair]==INVALID){offsets[pair]=i<<16u;++equation_pairs;}
                    offsets[pair]|=1u<<group;
                }
                equation_groups=U(order.size());
                if(equation_groups&&!enumerate([&](const Projected &tri,U id,U){
                    U layout=offsets[id/LANES],local=id%LANES,bit=1u<<(local/GROUP);
                    if(layout==INVALID||!(layout&bit))return;
                    U at=((layout>>16u)+std::popcount((layout&65535u)&(bit-1u)))*GROUP*4u+(local%GROUP)*4u;
                    auto eq=equation(tri);std::copy(eq.begin(),eq.end(),values.begin()+at);
                }))return 0u;
                stream<<equation_offsets.copy_from(offsets.data());
                if(!values.empty())stream<<equations.view(0u,values.size()).copy_from(values.data());
                stream<<synchronize();
            }
            front_refs=U(data.size());
            stream<<cells.copy_from(directory.data());if(!data.empty())stream<<refs.view(0u,data.size()).copy_from(data.data());stream<<synchronize();
            return 1u;
        }
    };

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
        // Optional exact source-only position/index cache. It never expands
        // per-instance geometry or copies normals, materials or LOD cuts.
        Buffer<U> shadow_offsets;
        Buffer<I4> shadow_positions;
        bool shadow_cached=false,shadow_complete=false;
        SunAtlas sun_atlas;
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
            return padded(p-e,p+e,physical,1u,blas);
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
                // Optional subcluster bounds may not prevent a resident scene
                // from loading. Invalidate only the BLAS leaf offsets.
                for(size_t i=0u;i<blas_leaf_count;++i)wide_leaves[i].w=INVALID;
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
            auto leaf_cost=[&](U begin) {
                double sum=0.;
                for(U k=begin;k<nodes[begin].x;++k)
                    if(nodes[k].z!=0u)
                        sum+=double(area(xyz(boxes[2u*k]),xyz(boxes[2u*k+1u])))*nodes[k].z;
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
                for(U level=1u;level<source.cut_count;++level) {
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
                if(it!=wide_roots.end()&&*it==leaf.w)
                    leaf.x=reflection_roots[size_t(it-wide_roots.begin())];
            }
            // The atlas replaces the light-space tree. Its directory and
            // compact front-layer list share a fixed geometry budget.
            uint64_t spend=bytes();
            uint64_t atlas_budget=std::min<uint64_t>(48u*1048576u,spare>spend?(spare-spend)/3u:0u);
            uint64_t slots=binding.vis.transforms.size()/3u,ray_bytes=slots*6u*sizeof(F4);
            constexpr uint64_t directory_bytes=uint64_t(SunAtlas::SIDE)*SunAtlas::SIDE*sizeof(I4);
            if(slots&&slots<=INVALID/6u&&atlas_budget>directory_bytes+ray_bytes+4u*1048576u){
                sun_atlas.renderer=renderer;sun_atlas.slots=U(slots);
                uint64_t max_id=0u,pair_total=0u;
                for(U draw:source_draws){const auto &d=scene.basic_draws[draw];
                    max_id=std::max(max_id,(uint64_t(d.first_cluster)+d.cluster_count)*LANES);
                    pair_total+=uint64_t(d.cluster_count)*d.instances.size();
                }
                sun_atlas.stride=max_id<=uint64_t(INVALID)/slots?1u:2u;
                uint64_t pair_bytes=0u;
                uint64_t pair_budget=std::min<uint64_t>(4u*1048576u,(atlas_budget-directory_bytes-ray_bytes)/8u);
                if(sun_atlas.stride==2u&&pair_total&&pair_total<=INVALID/LANES&&pair_total<=pair_budget/sizeof(luisa::uint2)){
                    auto &keys=sun_atlas.pair_keys;keys.reserve(size_t(pair_total));
                    for(U draw:source_draws){const auto &d=scene.basic_draws[draw];
                        for(U k=0u;k<d.cluster_count;++k)for(U logical:d.instances)
                            keys.push_back(luisa::make_uint2(d.first_cluster+k,binding.vis.physical_instance_slot(logical)));
                    }
                    std::sort(keys.begin(),keys.end(),SunAtlas::pair_less);
                    keys.erase(std::unique(keys.begin(),keys.end(),[](auto a,auto b){return a.x==b.x&&a.y==b.y;}),keys.end());
                    sun_atlas.pair_count=U(keys.size());pair_bytes=uint64_t(keys.size())*sizeof(luisa::uint2);
                    sun_atlas.pairs=upload(gpu,stream,keys);sun_atlas.stride=1u;
                    sun_atlas.footprint_refs=uint64_t(sun_atlas.pair_count)*LANES<=0x01000000ull;
                }
                sun_atlas.capacity=U((atlas_budget-directory_bytes-ray_bytes-pair_bytes)/sizeof(U));
                sun_atlas.cells=gpu.create_buffer<I4>(size_t(SunAtlas::SIDE)*SunAtlas::SIDE);
                sun_atlas.refs=gpu.create_buffer<U>(sun_atlas.capacity);
                sun_atlas.rays=gpu.create_buffer<F4>(size_t(slots)*6u);
                if(sun_atlas.pair_count){
                    uint64_t directory=uint64_t(sun_atlas.pair_count)*sizeof(U),budget=4u*1048576u;
                    if(directory+LANES*4u*sizeof(F4)<=budget){
                        sun_atlas.equation_capacity=U((budget-directory)/(4u*sizeof(F4)));
                        sun_atlas.equation_offsets=gpu.create_buffer<U>(sun_atlas.pair_count);
                        sun_atlas.equations=gpu.create_buffer<F4>(size_t(sun_atlas.equation_capacity)*4u);
                    }
                }
            }
            // The hot any-hit kernel needs only three coordinates and the
            // local triangle indices. Cache frequent source clusters first,
            // not the full Nanite LOD archive. All words are exactly decoded
            // from the resident source; partial caches retain packed fallback.
            const auto buffer_info=nanite_get_buffers(renderer);
            uint64_t cache_budget=std::min<uint64_t>(16u*1048576u,spare/8u);
            uint64_t directory=uint64_t(buffer_info.cluster_capacity)*sizeof(U);
            if(sun_atlas.enabled()&&buffer_info.packed_pages&&directory<cache_budget) {
                size_t capacity=size_t((cache_budget-directory)/sizeof(I4));
                std::vector<U> offsets(buffer_info.cluster_capacity,INVALID);
                std::vector<I4> decoded;
                decoded.reserve(capacity);
                auto priority=source_draws;
                std::stable_sort(priority.begin(),priority.end(),[&](U a,U b){
                    return scene.basic_draws[a].instances.size()>scene.basic_draws[b].instances.size();
                });
                shadow_complete=true;
                for(U draw:priority) {
                    const auto &d=scene.basic_draws[draw];
                    for(U k=0;k<d.cluster_count;++k) {
                        U count=scene.cluster_information(d,k).x;
                        if(!count)continue;
                        U id=d.first_cluster+k;
                        if(id>=offsets.size()||count>LANES){shadow_complete=false;continue;}
                        if(offsets[id]!=INVALID)continue;
                        if(decoded.size()+count>capacity){shadow_complete=false;continue;}
                        auto rec=scene.cluster_record(d,k);
                        // Prime the existing page/position decoder. Read
                        // triangle indices, then store only referenced lanes.
                        (void)triangle(rec.x,rec.y,0u);
                        U lanes=count;
                        std::array<U,LANES> indices{};
                        for(U t=0;t<count;++t) {
                            U v=indices[t]=nanite_packed::decode_channel(words,rec.y,3u,t);
                            lanes=std::max({lanes,(v&255u)+1u,((v>>8u)&255u)+1u,((v>>16u)&255u)+1u});
                        }
                        if(lanes>LANES||decoded.size()+lanes>capacity){shadow_complete=false;continue;}
                        offsets[id]=U(decoded.size());
                        for(U lane=0;lane<lanes;++lane){
                            auto v=positions[lane];
                            decoded.push_back(luisa::make_uint4(std::bit_cast<U>(v.x),std::bit_cast<U>(v.y),std::bit_cast<U>(v.z),indices[lane]));
                        }
                    }
                }
                if(!decoded.empty()){
                    shadow_offsets=upload(gpu,stream,offsets);
                    shadow_positions=upload(gpu,stream,decoded);
                    shadow_cached=true;
                }else shadow_complete=false;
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
        // Refill the existing bounded exact-position cache from actual
        // atlas pressure, not camera position or mesh instance count alone.
        void refresh_shadow_cache(Stream &stream) {
            if(!shadow_cached||shadow_complete||sun_atlas.hot_pairs.empty())return;
            size_t count=shadow_offsets.size(),capacity=shadow_positions.size();
            if(capacity<LANES)return;
            std::vector<uint64_t> frequency(count,0u);
            for(U i=0u;i<sun_atlas.pair_count;++i){U id=sun_atlas.pair_keys[i].x;
                if(id<count)frequency[id]+=sun_atlas.hot_pairs[i];
            }
            if(std::none_of(frequency.begin(),frequency.end(),[](auto n){return n!=0u;}))return;
            const auto &scene=*sun_atlas.renderer->generation->bindings->scene;
            struct Candidate {uint64_t score;U cluster,page,local,count;};
            std::vector<Candidate> candidates;
            std::vector<bool> seen(count,false);
            for(const auto &d:scene.basic_draws){
                if(d.cluster_level||d.instances.empty())continue;
                for(U k=0u;k<d.cluster_count;++k){
                    U id=d.first_cluster+k,n=scene.cluster_information(d,k).x;
                    if(id>=count||seen[id]||!n||n>LANES)continue;
                    seen[id]=true;auto r=scene.cluster_record(d,k);
                    uint64_t score=frequency[id]*1024u+std::min<size_t>(d.instances.size(),1023u);
                    candidates.push_back({score,id,r.x,r.y,n});
                }
            }
            std::sort(candidates.begin(),candidates.end(),[](auto a,auto b){return a.score>b.score;});
            candidates.resize(std::min(candidates.size(),capacity/LANES));
            std::sort(candidates.begin(),candidates.end(),[](auto a,auto b){return a.page<b.page||(a.page==b.page&&a.local<b.local);});
            std::vector<U> offsets(count,INVALID),words;
            std::vector<I4> decoded;decoded.reserve(capacity);
            U last=INVALID;
            for(auto c:candidates){
                if(c.page!=last){auto page=nanite_detail::decode_geometry_page(scene.pages[c.page],true);
                    words.resize(page.size()*4u);std::memcpy(words.data(),page.data(),words.size()*sizeof(U));last=c.page;}
                std::array<U,LANES> indices{};U lanes=c.count;
                for(U t=0u;t<c.count;++t){U v=indices[t]=nanite_packed::decode_channel(words,c.local,3u,t);
                    lanes=std::max({lanes,(v&255u)+1u,((v>>8u)&255u)+1u,((v>>16u)&255u)+1u});}
                if(lanes>LANES||decoded.size()+lanes>capacity)continue;
                offsets[c.cluster]=U(decoded.size());
                for(U i=0u;i<lanes;++i)decoded.push_back(luisa::make_uint4(
                    nanite_packed::decode_channel(words,c.local,0u,i),nanite_packed::decode_channel(words,c.local,1u,i),
                    nanite_packed::decode_channel(words,c.local,2u,i),indices[i]));
            }
            if(!decoded.empty())stream<<shadow_offsets.copy_from(offsets.data())<<shadow_positions.view(0u,decoded.size()).copy_from(decoded.data())<<synchronize();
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

        Ray(Float3 o,Float3 d,Float3 inv,UInt axes,Float3 shear)
            : origin(o),direction(d),inverse(inv),parallel(abs(d)<make_float3(1e-20f)),
              x(axes&3u),y((axes>>2u)&3u),z((axes>>4u)&3u),sx(shear.x),sy(shear.y),sz(shear.z)
        {}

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

        Vertices cached_vertices(UInt base,UInt t) const {
            UInt indices=geometry.shadow_positions->read(base+t).w;
            UInt a=indices&255u,b=(indices>>8u)&255u,c=(indices>>16u)&255u;
            auto pos=[&](UInt i){auto v=geometry.shadow_positions->read(base+i);return make_float3(as<float>(v.x),as<float>(v.y),as<float>(v.z));};
            return Vertices{pos(a),pos(b),pos(c),a,b,c};
        }

        UInt sun_certificate(UInt4 entry,UInt receiver,UInt instance,Float min_t,Float self_min_t,Float depth) const
        {
            UInt result=2u;
            if_(depth-min_t<=as<float>(entry.w),[&]{result=1u;}).else_([&]{
                if_(((entry.y&SunAtlas::WINNER)!=0u)&(as<float>(entry.z)<1e30f),[&]{
                    auto first=geometry.sun_atlas.ref(entry.x,UInt(0u));
                    if_(((first.x!=receiver)|(first.y!=instance))&
                        (depth-ite(first.y==instance,self_min_t,min_t)>as<float>(entry.z)),[&]{result=0u;});
                });
            });return result;
        }

        // A projected equation is a proof only outside the conservative
        // rounding/edge/depth interval. Every uncertain case uses the
        // same watertight triangle intersection as the original tracer.
        UInt sun_equation(UInt layout,UInt local,Float2 grid,Float depth,Float tolerance) const {
            UInt result=2u;
            if(geometry.sun_atlas.equation_capacity){
                UInt at=geometry.sun_atlas.equation_address(layout,local);
                if_(at!=INVALID,[&]{
                    auto e0=geometry.sun_atlas.equations->read(at);
                    if_(e0.w>0.f,[&]{
                        auto e1=geometry.sun_atlas.equations->read(at+1u),e2=geometry.sun_atlas.equations->read(at+2u),plane=geometry.sun_atlas.equations->read(at+3u);
                        auto p=make_float3(grid,1.f);
                        Float v0=dot(e0.xyz(),p),v1=dot(e1.xyz(),p),v2=dot(e2.xyz(),p),z=dot(plane.xyz(),p);
                        Bool outside=(v0< -e0.w)|(v1< -e1.w)|(v2< -e2.w)|(depth-tolerance<=z-plane.w);
                        Bool inside=(v0>e0.w)&(v1>e1.w)&(v2>e2.w)&(depth-tolerance>z+plane.w);
                        if_(outside,[&]{result=1u;}).else_([&]{if_(inside,[&]{result=0u;});});
                    });
                });
            }
            return result;
        }

        // Fast path for a complete ordinary list. No grouped mask loop,
        // spatial hierarchy, dynamic triangle range or certificate repeat.
        UInt sun_cell_simple(Float3 origin,UInt receiver,UInt instance,Float min_t,Float self_min_t,
            UInt4 entry,UInt cell,Float depth,Float2 grid) const {
            UInt total=entry.y&SunAtlas::COUNT_MASK,count=total;
            Bool capped=(entry.y&SunAtlas::CAPPED)!=0u;
            if_(!capped&(depth-min_t<=as<float>(entry.z)),[&]{count=min(count,(entry.y>>SunAtlas::HEAD_SHIFT)&SunAtlas::COUNT_MASK);});
            UInt result=1u,last_slot=INVALID,last_pair=INVALID,last_cluster=INVALID,layout=INVALID,cache_base=INVALID,axes=0u;
            UInt2 identity=make_uint2(INVALID);
            Bool valid=false;
            Float3 o=make_float3(0.f),d=make_float3(0.f),inv=make_float3(0.f),shear=make_float3(0.f);
            UInt depth_base=entry.x+total*geometry.sun_atlas.stride+ite(capped,2u,0u);
            UInt footprint=geometry.sun_atlas.footprint_bit(cell);
            for(auto k:dynamic_range(count)){
                if_(((entry.y&SunAtlas::DEPTH_INDEX)!=0u)&(k%SunAtlas::BLOCK==0u),[&]{
                    Float lo=as<float>(geometry.sun_atlas.refs->read(depth_base+k/SunAtlas::BLOCK));
                    // The winner stays first; all other ordinary entries
                    // are sorted within the front/tail depth partition.
                    if_(depth-min_t<=lo,[&]{break_();});
                });
                UInt id=INVALID,slot=INVALID,local=0u;
                if(geometry.sun_atlas.pair_count){
                    UInt word=geometry.sun_atlas.refs->read(entry.x+k);
                    if(geometry.sun_atlas.footprint_refs)if_(((word>>24u)&footprint)==0u,[&]{continue_();});
                    UInt key=geometry.sun_atlas.reference_key(word),pair=key/LANES;
                    local=key%LANES;
                    if_(pair!=last_pair,[&]{
                        last_pair=pair;identity=geometry.sun_atlas.pairs->read(pair);
                        if(geometry.sun_atlas.equation_capacity)layout=geometry.sun_atlas.equation_offsets->read(pair);
                    });
                    id=identity.x*LANES+local;slot=identity.y;
                }else {
                    auto ref=geometry.sun_atlas.ref(entry.x,k);id=ref.x;slot=ref.y;local=id%LANES;
                }
                if_((id!=receiver)|(slot!=instance),[&]{
                    Float tolerance=ite(slot==instance,self_min_t,min_t);
                    UInt proof=sun_equation(layout,local,grid,depth,tolerance);
                    if_(proof==0u,[&]{result=0u;});
                    if_(proof==2u,[&]{
                        if_(slot!=last_slot,[&]{
                            last_slot=slot;UInt at=slot*6u;
                            auto direction=geometry.sun_atlas.rays->read(at+3u);valid=direction.w!=0.f;
                            if_(valid,[&]{
                                auto a=geometry.sun_atlas.rays->read(at),b=geometry.sun_atlas.rays->read(at+1u),c=geometry.sun_atlas.rays->read(at+2u);
                                auto p=origin-make_float3(a.w,b.w,c.w);
                                o=make_float3(dot(a.xyz(),p),dot(b.xyz(),p),dot(c.xyz(),p))*direction.w;d=direction.xyz();
                                auto packed=geometry.sun_atlas.rays->read(at+4u);inv=packed.xyz();axes=as<U>(packed.w);shear=geometry.sun_atlas.rays->read(at+5u).xyz();
                            });
                        });
                        if_(valid,[&]{
                            UInt cluster=id/LANES;
                            if(geometry.shadow_cached)if_(cluster!=last_cluster,[&]{last_cluster=cluster;cache_base=geometry.shadow_offsets->read(cluster);});
                            Ray ray(o,d,inv,axes,shear);
                            auto test=[&](const Vertices &v){Float t=ray.intersect(v,Float(1e30f));if_((t<1e30f)&(t>tolerance),[&]{result=0u;});};
                            auto packed=[&]{
                                if(decoder.use_descriptors){auto c=decoder.cluster_descriptors->read(cluster);
                                    if_(c.z!=0u,[&]{test(decoder.vertices(Cluster{c.x,c.y!=0u,cluster},local));});}
                                else {auto rec=decoder.clusters->read(cluster);UInt page=decoder.table->read(rec.x);
                                    if_(page!=INVALID,[&]{test(decoder.vertices(decoder.cluster(page,rec.y,cluster),local));});}
                            };
                            if(geometry.shadow_cached){
                                if_(cache_base!=INVALID,[&]{test(cached_vertices(cache_base,local));});
                                if(!geometry.shadow_complete)if_(cache_base==INVALID,[&]{packed();});
                            }else packed();
                        });
                    });
                });
                if_(result==0u,[&]{break_();});
            }
            if_((result==1u)&capped,[&]{
                UInt at=entry.x+total*geometry.sun_atlas.stride;
                auto omitted=make_uint2(geometry.sun_atlas.refs->read(at),geometry.sun_atlas.refs->read(at+1u));
                auto winner=geometry.sun_atlas.ref(entry.x,UInt(0u));
                Float same=ite(winner.y==instance,self_min_t,min_t);
                if_((depth-same>as<float>(omitted.x))|(depth-min_t>as<float>(omitted.y)),[&]{result=3u;});
            });
            return result;
        }

        // Returns 0 = blocked, 1 = definitely clear, 2 = requires the
        // ordinary exact BVH. An incomplete list can prove a hit but never
        // a miss. Keep expensive fallback out of the ray-only shader.
        template<bool Preclassified=false>
        UInt sun_cell(Float3 origin,UInt receiver,UInt instance,Float min_t,Float self_min_t,
            UInt cell,Float depth,Float2 grid) const
        {
            Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
            auto triangle=[&](const Ray &ray,const Vertices &v,UInt id,UInt slot){
                Float t=ray.intersect(v,hit.distance);
                if_((t<hit.distance)&(t>ite(slot==instance,self_min_t,min_t)),[&]{hit.id=id;hit.instance=slot;hit.distance=t;});
            };
            auto range=[&](const Ray &ray,UInt cluster,UInt first,UInt end,UInt slot,UInt mask){
                auto test=[&](auto load){
                    for(auto t:dynamic_range(first,end)){
                        UInt id=cluster*LANES+t;
                        if_(((mask&(1u<<(t-first)))!=0u)&((id!=receiver)|(slot!=instance)),[&]{triangle(ray,load(t),id,slot);});
                        if_(hit.id!=INVALID,[&]{break_();});
                    }
                };
                auto packed=[&]{
                    auto run=[&](const Cluster &c){auto p=decoder.position_channels(c);test([&](UInt t){return decoder.vertices(c,t,p);});};
                    if(decoder.use_descriptors){auto c=decoder.cluster_descriptors->read(cluster);if_(c.z!=0u,[&]{run(Cluster{c.x,c.y!=0u,cluster});});}
                    else {auto rec=decoder.clusters->read(cluster);UInt page=decoder.table->read(rec.x);if_(page!=INVALID,[&]{run(decoder.cluster(page,rec.y,cluster));});}
                };
                if(geometry.shadow_cached) {
                    UInt base=geometry.shadow_offsets->read(cluster);
                    auto cached=[&]{test([&](UInt t){return cached_vertices(base,t);});};
                    if(geometry.shadow_complete){if_(base!=INVALID,[&]{cached();});}
                    else {if_(base!=INVALID,[&]{cached();}).else_([&]{packed();});}
                } else packed();
            };
            UInt result=4u;
            if_(cell!=INVALID,[&]{
                auto entry=geometry.sun_atlas.entry(cell);
                Float upper=as<float>(entry.z);
                UInt count=entry.y&SunAtlas::COUNT_MASK;
                Bool complete=(entry.y&SunAtlas::INCOMPLETE)==0u;
                // Full-depth upgrades keep the old front set first. If
                // the receiver lies before the depth cap, do not decode
                // any of the extra hidden layer candidates.
                if_(complete&((entry.y&(SunAtlas::CAPPED|SunAtlas::GROUPED))==0u)&(depth-min_t<=upper),[&]{count=min(count,(entry.y>>SunAtlas::HEAD_SHIFT)&SunAtlas::COUNT_MASK);});
                if constexpr(Preclassified)result=2u;
                else result=sun_certificate(entry,receiver,instance,min_t,self_min_t,depth);
                if_(result==2u,[&]{
                        result=ite(complete,UInt(3u),UInt(2u));
                        UInt last_slot=INVALID,axes=0u;
                        Bool valid=false;
                        Float3 o=make_float3(0.f),d=make_float3(0.f),inv=make_float3(0.f),shear=make_float3(0.f);
                        Bool group_list=(entry.y&SunAtlas::GROUPED)!=0u,shared=(entry.y&SunAtlas::SHARED)!=0u;
                        UInt child=1u<<(cell/SunAtlas::ROOTS),step=geometry.sun_atlas.stride+ite(group_list,2u,0u);
                        UInt blocks=entry.x+(entry.y&SunAtlas::COUNT_MASK)*step+ite((entry.y&SunAtlas::CAPPED)!=0u,2u,0u);
                        UInt k=0u;
                        loop([&]{
                            if_((k>=count)|(hit.id!=INVALID),[&]{break_();});
                            Bool block_relevant=true;
                            if_(((entry.y&SunAtlas::DEPTH_INDEX)!=0u)&(k%SunAtlas::BLOCK==0u),[&]{
                                Float lo=as<float>(geometry.sun_atlas.refs->read(blocks+k/SunAtlas::BLOCK));
                                if_(depth-min_t<=lo,[&]{break_();});
                            });
                            if_(group_list&(k%SunAtlas::BLOCK==0u),[&]{
                                UInt at=blocks+k/SunAtlas::BLOCK*2u;
                                UInt mask=geometry.sun_atlas.refs->read(at);
                                Float lo=as<float>(geometry.sun_atlas.refs->read(at+1u));
                                block_relevant=(!shared|((mask&child)!=0u))&(depth-min_t>lo);
                            });
                            if_(block_relevant,[&]{
                            UInt at=entry.x+k*step;
                            auto ref=geometry.sun_atlas.ref(at,UInt(0u));
                            Bool grouped=group_list&((k!=0u)|((entry.y&SunAtlas::WINNER)==0u));
                            Bool relevant=true;UInt mask=1u;
                            if(geometry.sun_atlas.footprint_refs)if_(!group_list,[&]{
                                relevant=((geometry.sun_atlas.refs->read(at)>>24u)&geometry.sun_atlas.footprint_bit(cell))!=0u;
                            });
                            if_(grouped,[&]{
                                mask=geometry.sun_atlas.refs->read(at+geometry.sun_atlas.stride);
                                Float lo=as<float>(geometry.sun_atlas.refs->read(at+geometry.sun_atlas.stride+1u));
                                relevant=(!shared|(((mask>>16u)&child)!=0u))&(depth-ite(ref.y==instance,self_min_t,min_t)>lo);
                            });
                            if(geometry.sun_atlas.equation_capacity){
                                if_(relevant,[&]{
                                    UInt key=geometry.sun_atlas.reference_key(geometry.sun_atlas.refs->read(at));
                                    UInt layout=geometry.sun_atlas.equation_offsets->read(key/LANES);
                                    if_(layout!=INVALID,[&]{
                                        UInt first=key%LANES,n=ite(grouped,UInt(SunAtlas::GROUP),UInt(1u));
                                        Float tolerance=ite(ref.y==instance,self_min_t,min_t);
                                        for(auto j:dynamic_range(n)){
                                            UInt bit=1u<<j;
                                            if_((mask&bit)!=0u,[&]{
                                                UInt id=ref.x+j;
                                                if_((id==receiver)&(ref.y==instance),[&]{mask&=~bit;}).else_([&]{
                                                    UInt proof=sun_equation(layout,first+j,grid,depth,tolerance);
                                                    if_(proof==1u,[&]{mask&=~bit;}).else_([&]{if_(proof==0u,[&]{hit.id=id;hit.instance=ref.y;});});
                                                });
                                            });
                                            if_(hit.id!=INVALID,[&]{break_();});
                                        }
                                    });
                                });
                            }
                            if_(relevant&((mask&255u)!=0u)&(hit.id==INVALID)&(grouped|(ref.x!=receiver)|(ref.y!=instance)),[&]{
                                if_(ref.y!=last_slot,[&]{
                                    last_slot=ref.y;UInt at=ref.y*6u;
                                    auto direction=geometry.sun_atlas.rays->read(at+3u);valid=direction.w!=0.f;
                                    if_(valid,[&]{
                                        auto a=geometry.sun_atlas.rays->read(at),b=geometry.sun_atlas.rays->read(at+1u),c=geometry.sun_atlas.rays->read(at+2u);
                                        auto p=origin-make_float3(a.w,b.w,c.w);
                                        o=make_float3(dot(a.xyz(),p),dot(b.xyz(),p),dot(c.xyz(),p))*direction.w;d=direction.xyz();
                                        auto packed=geometry.sun_atlas.rays->read(at+4u);inv=packed.xyz();axes=as<U>(packed.w);shear=geometry.sun_atlas.rays->read(at+5u).xyz();
                                    });
                                });
                                if_(valid,[&]{
                                    Ray ray(o,d,inv,axes,shear);UInt first=ref.x%LANES,end=first+1u;
                                    if_(grouped,[&]{end=min(first+SunAtlas::GROUP,decoder.info->read(ref.x/LANES).x);});
                                    range(ray,ref.x/LANES,first,end,ref.y,mask);
                                });
                            });
                            k+=1u;
                            }).else_([&]{k+=SunAtlas::BLOCK;});
                        });
                        if_(hit.id!=INVALID,[&]{result=0u;}).else_([&]{
                            if_(complete,[&]{
                                if_((entry.y&SunAtlas::CAPPED)==0u,[&]{result=1u;}).else_([&]{
                                    UInt at=entry.x+count*(geometry.sun_atlas.stride+ite((entry.y&SunAtlas::GROUPED)!=0u,2u,0u));
                                    auto omitted=make_uint2(geometry.sun_atlas.refs->read(at),geometry.sun_atlas.refs->read(at+1u));
                                    // Only the covering instance can use the
                                    // relaxed same-instance tolerance. Use
                                    // the strict tolerance for every other
                                    // omitted instance, regardless of LOD.
                                    auto winner=geometry.sun_atlas.ref(entry.x,UInt(0u));
                                    Float same=ite(winner.y==instance,self_min_t,min_t);
                                    if_((depth-same<=as<float>(omitted.x))&(depth-min_t<=as<float>(omitted.y)),[&]{result=1u;});
                                });
                            });
                        });
                });
            });return result;
        }

        // Parent-threaded BVH4 traversal: no per-ray traversal array and
        // no depth limit. Test all four child boxes together; on ascent
        // resume at the next sibling using the current closest distance.
        template<bool Any,typename Leaf>
        void walk(const Ray &ray,UInt root,Hit &hit,Leaf leaf) const
        {
            if constexpr(Any){
                UInt node=root,first=0u,depth=0u;
                UInt4 saved=make_uint4(0u);
                loop([&]{
                    if_((node==INVALID)|(hit.id!=INVALID),[&]{break_();});
                    UInt mask=0u;UInt4 refs=make_uint4(INVALID);Bool loaded=false;
                    if_(first<4u,[&]{
                        if_((first!=0u)&(depth<32u),[&]{
                            mask=(saved[min(depth/8u,3u)]>>(depth%8u*4u))&15u;
                        }).else_([&]{
                            refs=geometry.metadata->read(node);loaded=true;
                            auto near_t=ray.boxes4(geometry.bounds,node,hit.distance);
                            for(U k=0u;k<4u;++k)mask|=ite((refs[k]!=INVALID)&(near_t[k]<=hit.distance),UInt(1u<<k),UInt(0u));
                            mask&=15u<<first;
                        });
                    });
                    Bool descended=false;
                    if_(mask!=0u,[&]{
                        if_(!loaded,[&]{refs=geometry.metadata->read(node);});
                        for(auto lane:dynamic_range(first,4u)){
                            if_((mask&(1u<<lane))!=0u,[&]{
                                UInt ref=refs[lane];
                                if_((ref&Geometry::LEAF_BIT)!=0u,[&]{leaf(geometry.leaves->read(ref&~Geometry::LEAF_BIT));}).else_([&]{
                                    if_(depth<32u,[&]{
                                        UInt index=depth/8u,shift=depth%8u*4u;
                                        UInt remain=mask&(15u<<(lane+1u));
                                        saved[index]=(saved[index]&~(15u<<shift))|(remain<<shift);
                                    });
                                    node=ref;first=0u;depth+=1u;descended=true;break_();
                                });
                            });
                            if_(hit.id!=INVALID,[&]{break_();});
                        }
                    });
                    if_(!descended,[&]{
                        UInt parent=geometry.parents->read(node);
                        node=ite(parent==INVALID,UInt(INVALID),parent/4u);
                        first=parent%4u+1u;depth-=ite(depth>0u,1u,0u);
                    });
                });
                return;
            }
            UInt node=root,first=0u,depth=0u,pending=0u;
            loop([&]{
                if_(node==INVALID,[&]{break_();});
                if constexpr(Any)if_(hit.id!=INVALID,[&]{break_();});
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
                                leaf(geometry.leaves->read(ref&~Geometry::LEAF_BIT));
                            }).else_([&]{
                                if_(depth<32u,[&]{
                                    pending=(pending&~bit)|ite((mask>>(lane+1u))!=0u,bit,UInt(0u));
                                });
                                node=ref;first=0u;depth+=1u;descended=true;break_();
                            });
                        });
                        if constexpr(Any)if_(hit.id!=INVALID,[&]{break_();});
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

        template<bool Any=false,bool ManyHints=false,typename Hint=std::nullptr_t>
        Hit trace(Float3 origin,Float3 direction,Float limit,UInt receiver,UInt instance,UInt2 hint,Hint fallback=nullptr,
            Bool reflection_cut=Bool(false),Float min_t=Float(0.f),Float self_min_t=Float(0.f),
            UInt4 ids=make_uint4(INVALID),UInt4 slots=make_uint4(INVALID)) const
        {
            Hit hit{UInt(INVALID),UInt(INVALID),limit};
            UInt tested_id=INVALID,tested_slot=INVALID;
            auto triangle=[&](const Ray &ray,auto load,UInt local,UInt id,UInt slot){
                if_(((id!=receiver)|(slot!=instance))&((id!=tested_id)|(slot!=tested_slot)),[&]{
                    Float t=ray.intersect(load(local),hit.distance);
                    Bool valid=t<hit.distance;
                    if constexpr(Any)valid=valid&(t>ite(slot==instance,self_min_t,min_t));
                    if_(valid,[&]{hit.distance=t;hit.id=id;hit.instance=slot;});
                });
            };
            auto with_vertices=[&](UInt cluster,const Cluster &c,auto run){
                if constexpr(Any){
                    if(geometry.shadow_cached){
                        UInt base=geometry.shadow_offsets->read(cluster);
                        Decoder::PositionChannels channels{make_uint4(0u),make_uint4(0u),make_uint4(0u)};
                        if_(base==INVALID,[&]{channels=decoder.position_channels(c);});
                        run([&](UInt t){
                            Vertices v{make_float3(0.f),make_float3(0.f),make_float3(0.f),UInt(0u),UInt(0u),UInt(0u)};
                            if_(base!=INVALID,[&]{v=cached_vertices(base,t);}).else_([&]{v=decoder.vertices(c,t,channels);});
                            return v;
                        });
                        return;
                    }
                }
                auto channels=decoder.position_channels(c);
                run([&](UInt t){return decoder.vertices(c,t,channels);});
            };
            auto test_hint=[&](UInt2 candidate) {
                if_((candidate.x!=INVALID)&((candidate.x!=receiver)|(candidate.y!=instance))&
                    (!reflection_cut|(candidate.y!=instance)),[&]{
                    decoder.triangle(candidate.x,candidate.y,[&](const Cluster &c,UInt local,UInt){
                        auto test=[&](const Ray &ray){
                            with_vertices(candidate.x/LANES,c,[&](auto load){triangle(ray,load,local,candidate.x,candidate.y);});
                        };
                        auto regular=[&]{
                            auto m=decoder.transform(candidate.y);
                            if_(abs(m.det)>1e-20f,[&]{
                                Float inverse_det=m.inv_det;
                                test(Ray(m.local_point(origin,inverse_det),m.local_vector(direction,inverse_det)));
                            });
                        };
                        regular();
                    });
                });
            };
            if constexpr(ManyHints) {
                // In an uncertain map cell try nearby casters first.
                // A positive ray intersection avoids walking the BVH;
                // none of these hints may certify an unoccluded ray.
                UInt hint_count=5u;

                for(auto k:dynamic_range(hint_count)) {
                    if_(hit.id!=INVALID,[&]{break_();});
                    UInt j=min(k-1u,3u);
                    UInt2 candidate=ite(k==0u,hint,make_uint2(ids[j],slots[j]));
                    Bool duplicate=(k!=0u)&(candidate.x==hint.x)&(candidate.y==hint.y);
                    if_(k>1u,[&]{
                        for(auto i:dynamic_range(j))duplicate=duplicate|((ids[i]==candidate.x)&(slots[i]==candidate.y));
                    });
                    if_(!duplicate,[&]{test_hint(candidate);});
                }
            } else test_hint(hint);
            if constexpr (!std::is_same_v<Hint,std::nullptr_t>)
                if_(hit.id==INVALID,[&]{test_hint(fallback());});
            tested_id=hit.id;tested_slot=hit.instance;
            auto traverse=[&]{
                Ray world(origin,direction);
                walk<Any>(world,UInt(geometry.root),hit,[&](UInt4 meta){
                    auto m=decoder.transform(meta.y);
                    if_(abs(m.det)>1e-20f,[&]{
                        Float inverse_det=m.inv_det;
                        Ray ray(m.local_point(origin,inverse_det),m.local_vector(direction,inverse_det));
                        UInt blas=ite(reflection_cut&(meta.y!=instance),meta.x,meta.w);
                        walk<Any>(ray,blas,hit,[&](UInt4 leaf){
                            auto test_cluster=[&](const Cluster &c){
                                with_vertices(leaf.y,c,[&](auto load){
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
                                                triangle(ray,load,t,leaf.y*LANES+t,meta.y);
                                                if constexpr(Any)if_(hit.id!=INVALID,[&]{break_();});
                                            }
                                        });
                                        if constexpr(Any)if_(hit.id!=INVALID,[&]{break_();});
                                    }
                                });
                            };
                            if(decoder.use_descriptors) {
                                auto c=decoder.cluster_descriptors->read(leaf.y);
                                if_(c.z!=0u,[&]{test_cluster(Cluster{c.x,c.y!=0u,leaf.y});});
                            } else {
                                auto rec=decoder.clusters->read(leaf.y);
                                UInt page=decoder.table->read(rec.x);
                                if_(page!=INVALID,[&]{test_cluster(decoder.cluster(page,rec.y,leaf.y));});
                            }
                        });
                    });
                });
            };
            if constexpr(Any) { if_(hit.id==INVALID,[&]{traverse();}); }
            else traverse();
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

    static constexpr U INVALID = cubemap::INVALID;
    static constexpr U SIDE = cubemap::SIDE, SUN_SIDE = cubemap::SUN_SIDE, STEP = cubemap::STEP;
    cubemap::Decoder _decoder;
    cubemap::Geometry _geometry;
    cubemap::Materials _materials;
    cubemap::Tracer _tracer;
    Image _image, _exact, _preview_color;
    HitImage _cube,_sun;

    HitImage _preview;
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
    using PreviewShader = luisa::compute::Shader2D<HitImage,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    using ResolveShader = luisa::compute::Shader2D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    using ExactShader = luisa::compute::Shader2D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U,U>;
    CaptureShader _capture;
    SunShader _capture_sun;
    luisa::compute::Shader1D<F3> _prepare_sun_rays;
    luisa::compute::Shader1D<F3,F3> _prepare_sun_constants;
    PreviewShader _trace_preview;
    ResolveShader _resolve;
    luisa::compute::Shader2D<Image,F3,F3,F3,F3,F3,F3,F3,F3,U,U,U,U> _direct,_direct_coherent;
    bool _coherent_available=false,_use_coherent=false;
    using CorrectionShader = luisa::compute::Shader1D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    CorrectionShader _shadow_correct,_legacy_correct;
    ExactShader _trace_exact;
    luisa::compute::Shader2D<> _publish;
    luisa::compute::Event _done;
    bool _inflight=false, _exact_valid=false, _turn=false;
    bool _sun_atlas_pending=true;
    U _sun_atlas_ready=0u;
    U _faces=0u, _light_faces=0u, _cube_row=0u, _cube_atlas=INVALID;
    U _sun_rows=0u, _exact_rows=0u, _sun_slots=0u,_sun_key_bits=0u,_sun_key_mask=0u;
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
            auto delta=position-(cubemap::constant(_probe)-light.f*(2.f*_radius));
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
        auto p=origin-cubemap::constant(_probe);
        auto uv=make_float2(dot(p,light.r),-dot(p,light.u))/sun_extent(light.r,light.u);
        using Atlas=cubemap::SunAtlas;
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
    luisa::compute::Float shadow_epsilon(const cubemap::Surface &s) const
    {
        using namespace luisa::compute;
        auto p=abs(s.position);
        return max(.25f*_bias,2e-6f*max(p.x,max(p.y,p.z)));
    }

    template<bool ManyHints=false>
    luisa::compute::Float shadow_ray(const cubemap::Surface &surface,
        luisa::compute::Float3 toward_light,luisa::compute::Float limit,
        luisa::compute::UInt2 hint,
        luisa::compute::UInt4 ids=luisa::compute::make_uint4(INVALID),
        luisa::compute::UInt4 slots=luisa::compute::make_uint4(INVALID))
    {
        using namespace luisa::compute;
        Float eps=shadow_epsilon(surface);
        Float incidence=max(dot(surface.geometric,toward_light),.001f);
        Float same_min=eps+surface.lod_error/incidence;
        auto hit=_tracer.trace<true,ManyHints>(surface.position,toward_light,max(limit-eps,0.f),
            surface.id,surface.instance,hint,nullptr,Bool(false),eps,same_min,ids,slots);
        return ite(hit.id==INVALID,1.f,0.f);
    }

    // Use the shadow map for broad uniform regions while moving. For
    // mixed or fractional cells, check the exact ray. A missed candidate
    // is never taken as proof of light: BVH traversal continues to any hit.
    // The stationary pass bypasses the map classification entirely.
    template<bool ManyHints=false>
    luisa::compute::Float sun_shadow_ray(const cubemap::Surface &surface,const Lighting &light,
        luisa::compute::UInt2 hint,luisa::compute::UInt4 ids=luisa::compute::make_uint4(INVALID),
        luisa::compute::UInt4 slots=luisa::compute::make_uint4(INVALID))
    {
        using namespace luisa::compute;
        Float visible=1.f;
        auto ordinary=[&]{visible=shadow_ray<ManyHints>(surface,-light.f,Float(1e30f),hint,ids,slots);};
        if(_geometry.sun_atlas.enabled()) {
            if_((light.flags>>8u)!=0u,[&]{
                Float eps=shadow_epsilon(surface),self_min=eps+surface.lod_error/max(dot(surface.geometric,-light.f),.001f);
                Float2 grid=make_float2(0.f);auto query=sun_query(surface.position,light,&grid);
                UInt result=_tracer.sun_cell(surface.position,surface.id,surface.instance,eps,self_min,query.x,as<float>(query.y),grid);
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
    luisa::compute::Float sun_map_visibility(const cubemap::Surface &surface,const Lighting &light,luisa::compute::Bool *uncertain=nullptr)
    {
        using namespace luisa::compute;
        auto p=surface.position,n=surface.geometric;
        auto projection=_sun_constants->read(0u);
        auto extent=projection.xy(),texel=projection.zw();
        Float footprint=max(texel.x,texel.y);
        Float incidence=max(-dot(n,light.f),0.f);
        // Use the same light-space origin as the bake. Moving the receiver
        // sideways before choosing the texel can sample a different roof tile.
        auto delta=p-(cubemap::constant(_probe)-light.f*(2.f*_radius));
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
    luisa::compute::Float sun_visibility(const cubemap::Surface &surface,const Lighting &light,luisa::compute::Bool *uncertain=nullptr,ShadowWork *work=nullptr)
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
                    work->simple_sun=(entry.y&(cubemap::SunAtlas::GROUPED|cubemap::SunAtlas::INCOMPLETE))==0u;
            });
        });
        if_(certified==2u,[&]{visibility=sun_map_visibility<Quality>(surface,light,uncertain);})
            .else_([&]{visibility=cast<float>(certified);});
        return visibility;
    }

    template<ShadowQuality Quality>
    luisa::compute::Float source_visibility(const cubemap::Surface &surface,luisa::compute::Float3 source,luisa::compute::UInt index,luisa::compute::Bool *uncertain=nullptr,luisa::compute::UInt2 *selected=nullptr)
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
    luisa::compute::Float3 diffuse(const cubemap::Surface &surface,const Lighting &lights,ShadowWork *work=nullptr,luisa::compute::UInt cached_sun=luisa::compute::UInt(INVALID))
    {
        using namespace luisa::compute;
        auto mat=surface.material_data;
        Float3 incoming=make_float3(0.f),lit_incoming=make_float3(0.f),upper=make_float3(0.f),lit_upper=make_float3(0.f);
        if_((lights.flags&1u)!=0u,[&]{
            Float cosine=max(dot(surface.normal,-lights.f),0.f);
            if_((cosine>0.f)&(dot(surface.geometric,-lights.f)>0.f),[&]{
                Float visibility=1.f;
                if constexpr(Quality==ShadowQuality::Exact)
                    visibility=sun_shadow_ray(surface,lights,sun_hint(surface.position,lights));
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
                positions[k]=cubemap::constant(s.position);normals[k]=cubemap::constant(s.normal);
                flux[k]=cubemap::constant(s.flux);areas[k]=s.area;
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
                        vis=shadow_ray(surface,d/dist,dist,source_hint(-d,k,lights.flags));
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
                    for(U k=0;k<3u;++k)work->bounds_valid=work->bounds_valid&cubemap::finite(high[k])&cubemap::finite(high_lit[k])&
                        cubemap::finite(color[k])&(color[k]>=0.f)&(upper[k]>=incoming[k]);
                    work->upper_direct=cubemap::safe_rgb(high);
                    if_(work->sun,[&]{work->lit_upper_direct=cubemap::safe_rgb(high_lit);});
                });
            });
        } else if_(lit,[&]{result=_materials.color(surface,mat,lights.model,_decoder)*incoming;});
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

    template<ShadowQuality Quality=ShadowQuality::Exact>
    luisa::compute::Float3 reflection(const cubemap::Surface &s,luisa::compute::Float3 ray,const Lighting &lights,
        luisa::compute::UInt2 candidate,cubemap::Hit &hit)
    {
        using namespace luisa::compute;
        Float3 result=make_float3(0.f);
        auto direction=reflected_direction(s,ray);
        Float eps=max(1e-5f,1e-6f*max(abs(s.position.x),max(abs(s.position.y),abs(s.position.z))));
        auto origin=s.position+s.geometric*eps;
        if_(dot(direction,s.geometric)>0.f,[&]{
            auto q=_tracer.trace(origin,direction,Float(1e30f),s.id,s.instance,candidate,
                [&]{return probe_sample(s.position,direction,lights.faces).xy();},Bool(true));
            hit.id=q.id;hit.instance=q.instance;hit.distance=q.distance;
            if_(q.id!=INVALID,[&]{
                _decoder.surface(q.id,q.instance,origin+direction*q.distance,direction,
                    _materials.data,_materials.count,lights.model,((lights.flags&1u)!=0u)|(lights.lights!=0u),
                    [&](const cubemap::Surface &secondary){
                    result=diffuse<Quality>(secondary,lights)+secondary.material_data.xyz();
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

    template<bool Reflective=true,bool Interactive=false,ShadowQuality Quality=ShadowQuality::Hybrid,typename Reflect>
    void shade(luisa::compute::ImageFloat &output,luisa::compute::UInt2 xy,luisa::compute::Float3 eye,
        luisa::compute::Float3 f,luisa::compute::Float3 r,luisa::compute::Float3 u,
        luisa::compute::Float mirror,const Lighting &lights,Reflect reflect,ShadowWork *work=nullptr,luisa::compute::UInt cached_sun=luisa::compute::UInt(INVALID))
    {
        using namespace luisa::compute;
        Float3 rgb=make_float3(0.f),lit_rgb=make_float3(0.f),upper_rgb=make_float3(0.f),lit_upper_rgb=make_float3(0.f);
        Bool need_normal=((lights.flags&1u)!=0u)|(lights.lights!=0u);
        if constexpr(Reflective)need_normal=need_normal|(mirror>0.f);
        _decoder.primary<false,!Reflective>(xy,eye,f,r,u,_materials.data,_materials.count,lights.model,need_normal,[&](const cubemap::Surface &s,Float3 ray,Float z){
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
        luisa::compute::UInt2 xy,const cubemap::Surface &s,luisa::compute::Float depth)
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
            auto half=cubemap::constant((_geometry.hi-_geometry.lo)*.5f);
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
                cubemap::Ray ray(make_float3(0.f),d);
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
        _trace_preview=gpu.compile<2>([&](ImageUInt current,
            Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sf,Float3 sr,Float3 su,
            Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            auto cell=dispatch_id().xy();
            auto xy=min(cell*STEP+STEP/2u,make_uint2(_decoder.buffers.width-1u,_decoder.buffers.height-1u));
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            Float3 rgb=make_float3(0.f);Float encoded=0.f,z=1e30f;
            UInt receiver=INVALID;
            UInt2 candidate=make_uint2(INVALID);
            _decoder.primary<true>(xy,eye,f,r,u,_materials.data,_materials.count,lighting.model,Bool(true),[&](const cubemap::Surface &s,Float3 ray,Float depth){
                if_(fresnel_weight(s,ray,mirror)>cubemap::PREVIEW_MIN_FRESNEL,[&]{
                    // Interactive reflection is a bounded lookup into the
                    // already baked, box-projected probe. No BVH traversal.
                    auto sample=probe_sample(s.position,reflected_direction(s,ray),faces);
                    if_(sample.w!=INVALID,[&]{
                        Bool valid=sample.x==INVALID;
                        if_(sample.x!=INVALID,[&]{
                            UInt face=sample.w/(SIDE*SIDE),texel=sample.w%(SIDE*SIDE);
                            auto d=sample_face_direction(face,make_uint2(texel%SIDE,texel/SIDE));
                            Float3 point=cubemap::constant(_probe)+d*as<float>(sample.z);
                            if_(((sample.x!=s.id)|(sample.y!=s.instance))&(dot(point-s.position,s.geometric)>_bias),[&]{
                                _decoder.surface(sample.x,sample.y,point,d,_materials.data,_materials.count,
                                    lighting.model,((flags&1u)!=0u)|(lights!=0u),[&](const cubemap::Surface &secondary){
                                    rgb=diffuse<ShadowQuality::Map>(secondary,lighting)+secondary.material_data.xyz();
                                    valid=true;candidate=sample.xy();
                                });
                            });
                        });
                        // An unfinished/invalid probe must not replace the
                        // receiver's direct lighting with a black reflection.
                        if_(valid,[&]{
                            receiver=s.instance;z=depth;
                            auto n=clamp(s.normal*.5f+.5f,make_float3(0.f),make_float3(1.f))*255.f+.5f;
                            encoded=cast<float>(1u+cast<U>(n.x)+(cast<U>(n.y)<<8u)+(cast<U>(n.z)<<16u));
                        });
                    });
                });
            });
            current.write(cell,make_uint4(candidate.x,candidate.y,receiver,as<U>(z)));
            _preview_color->write(cell,make_float4(cubemap::safe_rgb(rgb),encoded));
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
                UInt root=_sun_records->read(record*SUN_WORDS+4u).x&(cubemap::SunAtlas::ROOTS-1u);
                return (root%cubemap::SunAtlas::SIDE)/128u+8u*(root/cubemap::SunAtlas::SIDE/128u);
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
                if_((id!=INVALID)&(id/cubemap::LANES<_decoder.buffers.cluster_capacity)&
                    (instance!=INVALID)&(instance<U(_decoder.colors.size()))&
                    cubemap::finite(z)&(z>0.f)&(z<1e29f),[&]{
                    auto meta=_decoder.info->read(id/cubemap::LANES);
                    if_(id%cubemap::LANES<meta.x,[&]{rgb=_materials.material(meta.w).xyz();});
                });
                output.write(xy,cubemap::display_color(rgb));
            }).else_([&]{
                ShadowWork work;
                shade<false,false,ShadowQuality::Classify>(output,xy,eye,f,r,u,Float(0.f),lighting,
                    [](const cubemap::Surface &,Float3,Float){return make_float3(0.f);},&work);
                enqueue_shadow(xy,work,flags,coalesce);
            });
        });};
        _decoder.coherent_primary=false;_direct=compile_direct();
        if(_coherent_available){_decoder.coherent_primary=true;_direct_coherent=compile_direct();_decoder.coherent_primary=false;}
        _resolve=gpu.compile<2>([&](ImageFloat output,ImageUInt samples,Float3 eye,Float3 f,Float3 r,Float3 u,
            Float3 sun,Float3 sf,Float3 sr,Float3 su,Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            auto xy=dispatch_id().xy();
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            ShadowWork work;
            shade<true,true,ShadowQuality::Classify>(output,xy,eye,f,r,u,mirror,lighting,
                [&](const cubemap::Surface &s,Float3,Float depth){return preview_reflection(samples,xy,s,depth);},&work);
            enqueue_shadow(xy,work,flags,coalesce);
        });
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
                        positions[k]=cubemap::constant(_geometry.lights[k].position);flux[k]=cubemap::constant(_geometry.lights[k].flux);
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
                        [&](const cubemap::Surface &s,Float3,Float depth){return preview_reflection(samples,xy,s,depth);},nullptr,cached);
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
                    [&](const cubemap::Surface &s,Float3,Float depth){return preview_reflection(samples,xy,s,depth);});
            });
        });
        _trace_exact=gpu.compile<2>([&](ImageFloat output,ImageUInt samples,
            Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sf,Float3 sr,Float3 su,
            Float mirror,UInt flags,UInt faces,UInt lights,UInt model,UInt row){
            set_block_size(8u,8u);
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            Lighting lighting{sun,sf,sr,su,flags,faces,lights,model!=0u};
            shade<true,false,ShadowQuality::Exact>(output,xy,eye,f,r,u,mirror,lighting,[&](const cubemap::Surface &s,Float3 ray,Float){
                cubemap::Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
                UInt2 candidate=make_uint2(INVALID);
                if_(faces!=0u,[&]{
                    auto old=samples.read(xy/STEP);
                    if_(old.y!=old.z,[&]{candidate=old.xy();});
                });
                return reflection(s,ray,lighting,candidate,hit);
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
                if (reflect){++_faces;dirty=true;}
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
        _decoder.prepare_transforms(gpu,stream);
        _decoder.prepare_cache(gpu,stream,renderer);
        _decoder.prepare_descriptors(gpu,stream,renderer);
        if(_geometry.shadow_cached&&!_decoder.use_decoded){
            _decoder.primary_offsets=&_geometry.shadow_offsets;
            _decoder.primary_positions=&_geometry.shadow_positions;
        }
        // Display-ready output, with the original tonemap applied in shade().
        _image=gpu.create_image<float>(PixelStorage::BYTE4,size);
        _exact=gpu.create_image<float>(PixelStorage::BYTE4,size);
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
        uint64_t ids=uint64_t(_decoder.buffers.cluster_capacity)*cubemap::LANES;
        if(_geometry.sun_atlas.pair_count||(slots&&slots<=INVALID&&ids<=uint64_t(INVALID)/slots))_sun_slots=U(slots);
        if(_geometry.sun_atlas.pair_count&&slots){
            uint64_t keys=uint64_t(_geometry.sun_atlas.pair_count)*cubemap::LANES;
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
        auto eye=cubemap::f3(camera.position[0],camera.position[1],camera.position[2]);
        auto f=cubemap::f3(camera.forward[0],camera.forward[1],camera.forward[2]);
        auto r=cubemap::f3(camera.right[0],camera.right[1],camera.right[2])*(camera.tan_half_fov_y*float(size.x)/float(size.y));
        auto u=cubemap::f3(camera.up[0],camera.up[1],camera.up[2])*camera.tan_half_fov_y;
        auto sun=cubemap::f3(settings.sun_color[0],settings.sun_color[1],settings.sun_color[2])*settings.sun_strength;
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
        classify(flags);prepare();local();prepare();fallback();emitters(flags);legacy(flags);stream.synchronize();_exact_valid=false;_exact_rows=0u;
        auto pipeline_run=[&](bool sorted){classify(flags);prepare();if(sorted)local_sorted();else local();prepare();fallback();emitters(flags);legacy(flags);};
        double baseline=median(none,[&]{pipeline_run(false);});
        double sorted_ms=initial[SIMPLE_COUNT]>=4096u?median(none,[&]{pipeline_run(true);}):0.;
        _sun_sort_enabled=sorted_ms>0.&&sorted_ms+std::max(.25,baseline*.04)<baseline;
        double pipeline=_sun_sort_enabled?sorted_ms:baseline;
        // Restore the selected path after the independent comparison.
        pipeline_run(_sun_sort_enabled);stream.synchronize();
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
        auto eye=cubemap::f3(camera.position[0],camera.position[1],camera.position[2]);
        auto f=cubemap::f3(camera.forward[0],camera.forward[1],camera.forward[2]);
        auto r=cubemap::f3(camera.right[0],camera.right[1],camera.right[2])*(camera.tan_half_fov_y*float(size.x)/float(size.y));
        auto u=cubemap::f3(camera.up[0],camera.up[1],camera.up[2])*camera.tan_half_fov_y;
        auto color=[](const std::array<float,3> &v){return cubemap::f3(v[0],v[1],v[2]);};
        auto sun=color(settings.sun_color)*(settings.sun_enabled?settings.sun_strength:0.f);
        auto flags=[&]{return U(settings.sun_enabled && settings.sun_strength>0.f)|
            (_sun_rows==SUN_SIDE?2u:0u)|((_light_faces/6u)<<2u)|(_sun_atlas_ready<<8u);};
        const bool refine=settings.reflectivity>0.f||(flags()&1u)!=0u||_geometry.light_count!=0u;
        if (dirty)
        {
            _exact_valid=!refine;_exact_rows=0u;
        }
        bool published=false,preview_dirty=dirty;
        if (settled && !_inflight && !dirty && !_exact_valid && _exact_rows==size.y)
        {
            stream<<_publish().dispatch(size);
            _exact_valid=true;published=true;
        }

        bool submitted=false;
        if (settled && !_inflight)
        {
            if (_turn || _exact_valid || dirty)submitted=bake(stream,preview_dirty);
            if (!submitted && !dirty && !_exact_valid && _exact_rows<size.y)
            {
                // All direct lights use exact any-hit rays in this pass.
                // Keep its work bounded even when reflections are disabled
                // or there are several emitters. Baking can proceed between
                // strips and never invalidates a completed exact image.
                U sources=U((flags()&1u)!=0u)+_geometry.light_count;
                U work=std::max(1u,sources)*(settings.reflectivity>0.f?2u:1u);
                U rows=std::min(std::max(1u,std::min(8u,size.y/(64u*work))),size.y-_exact_rows);
                stream<<_trace_exact(_exact,_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                    settings.reflectivity,flags(),_faces,_geometry.light_count,U(settings.model_materials),_exact_rows)
                    .dispatch(luisa::make_uint2(size.x,rows));
                _exact_rows+=rows;submitted=true;
            }
            if (!submitted)submitted=bake(stream,preview_dirty);
            if (submitted)
            {
                stream<<_done.signal();_inflight=true;_turn=!_turn;
            }
        }
        _previous=settings;
        if (!preview_dirty||(!dirty&&refine&&_exact_valid))return published;
        auto active=flags();
        U lights=_light_faces/6u;
        bool correct=((active&3u)==3u)||lights!=0u;
        if(correct)stream<<_shadow_reset().dispatch(1u);
        float mirror=settings.reflectivity>0.f&&_faces?settings.reflectivity:0.f;
        if(mirror==0.f) {
            auto &shader=_use_coherent?_direct_coherent:_direct;
            stream<<shader(_image,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                active,_faces,lights,U(settings.model_materials)).dispatch(size);
        } else {
            stream<<_trace_preview(_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                mirror,active,_faces,lights,U(settings.model_materials)).dispatch(_preview_color.size());
            stream<<_resolve(_image,_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                mirror,active,_faces,lights,U(settings.model_materials)).dispatch(size);
        }
        if(correct) {
            stream<<_shadow_prepare(_shadow_args,_sun_args,_sun_complex_args,_sun_fallback_args,_legacy_args).dispatch(1u);
            if(_sun_capacity&&_sun_atlas_ready){
                bool spatial=_sun_sort_enabled&&mirror==0.f;
                if(spatial)sort_sun(stream);
                stream<<_sun_correct(_image,_sun_f,_sun_r,_sun_u,active|(spatial?SORT_FLAG:0u)).dispatch(_sun_args,0u,1u);
                stream<<_sun_complex(_image,_sun_f,_sun_r,_sun_u,active).dispatch(_sun_complex_args,0u,1u);
                stream<<_shadow_prepare(_shadow_args,_sun_args,_sun_complex_args,_sun_fallback_args,_legacy_args).dispatch(1u);
                stream<<_sun_fallback(_image,_sun_f,_sun_r,_sun_u,active).dispatch(_sun_fallback_args,0u,1u);
            }
            stream<<_shadow_correct(_image,_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                mirror,active,_faces,lights,U(settings.model_materials)).dispatch(_shadow_args,0u,1u);
            stream<<_legacy_correct(_image,_preview,eye,f,r,u,sun,_sun_f,_sun_r,_sun_u,
                mirror,active,_faces,lights,U(settings.model_materials)).dispatch(_legacy_args,0u,1u);
        }
        return true;
    }
};
