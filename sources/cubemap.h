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
    static constexpr U SKY_GRID = 64u, SKY_SPP = 16u;
    static constexpr float PI = 3.14159265359f;
    static constexpr float PREVIEW_MIN_FRESNEL=.02f,PREVIEW_FULL_FRESNEL=.04f;

    typedef struct Settings
    {
        bool model_materials = true;
        float reflectivity = .009f;
        bool sun_enabled = true, sky_enabled = true;
        std::array<float, 3> sun_color{1.f, 1.f, 1.f}, sky_color{1.f, 1.f, 1.f};
        float sun_strength = 2.f, sun_azimuth = 35.f, sun_elevation = 65.f;
        float environment = .284f;

        bool operator==(const Settings &) const = default;
    } Settings;


    typedef struct Progress {
        U faces = 0u, light_faces = 0u, total_light_faces = 0u;
        U sun_rows = 0u, sky_samples = 0u, total_sky_samples = 0u;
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
        Float2 uv;
        Float3 color;
        Float4 material_data;
        UInt id, instance;
        Bool textured;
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
        bool use_decoded=false;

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
                UInt header = c.address+1u+k*3u;
                UInt base = word(header), bits = word(header+1u);
                result = base;
                if_(bits != 0u, [&] {
                    UInt bit = i*bits, address = c.address+word(header+2u)+bit/32u;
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
                UInt header=c.address+1u+k*3u;
                UInt base=word(header),bits=word(header+1u);
                result=make_uint3(base);
                if_(bits!=0u,[&]{
                    UInt payload=c.address+word(header+2u);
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
                    UInt h=c.address+1u+k*3u;
                    p.base[k]=word(h);p.bits[k]=word(h+1u);p.payload[k]=c.address+word(h+2u);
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
            // The source is resident and immutable for this entire renderer
            // lifetime. Cap memory at 8 MiB and leave the large-scene path
            // completely untouched. The cache is indexed by shared clusters.
            if(!buffers.packed_pages||!buffers.cluster_capacity||std::getenv("LUISA_DISABLE_ATTRIBUTE_CACHE"))return;
            const auto &binding=*renderer->generation->bindings;
            if(!binding.scene->basic_resident_only)return;
            uint64_t bytes=uint64_t(buffers.cluster_capacity)*NANITE_WORDS_PER_CLUSTER*sizeof(I4);
            uint64_t budget=nanite_detail::basic_gpu_resident_budget_bytes();
            if(bytes>8u*1048576u||(budget&&(binding.vis.inventory.total>=budget||
                bytes>(budget-binding.vis.inventory.total)/16u)))return;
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
            std::fprintf(stderr,"[cubemap] %.2f MiB immutable local attribute cache\n",double(bytes)/1048576.);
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
                    Float2 tex=make_float2(0.f);
                    Float4 mat=make_float4(0.f,0.f,0.f,-1.f);
                    Float3 color=make_float3(0.f);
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
                        if_(normals,[&]{
                            auto bits=channel3(c,4u,v.ia,v.ib,v.ic);
                            auto local_n=normal(bits.x)*(1.f-u-w)+normal(bits.y)*u+normal(bits.z)*w;
                            n=safe_normal(m.normal(local_n),gn);
                            if_(dot(n,gn)<0.f,[&]{n=-n;});
                        });
                        if constexpr(!ReceiverOnly)if_(textured,[&]{
                            auto us=channel3(c,5u,v.ia,v.ib,v.ic),vs=channel3(c,6u,v.ia,v.ib,v.ic);
                            auto a=make_float2(as<float>(us.x),as<float>(vs.x));
                            auto b=make_float2(as<float>(us.y),as<float>(vs.y));
                            auto d=make_float2(as<float>(us.z),as<float>(vs.z));
                            tex=a*(1.f-u-w)+b*u+d*w;
                            textured=finite(tex.x)&finite(tex.y);
                        });
                    });
                    if constexpr(!ReceiverOnly)if_(model&!textured,[&]{color=colors->read(instance).xyz();});
                    if_(dot(gn,direction)>0.f,[&]{gn=-gn;n=-n;});
                    fn(Surface{p,n,gn,tex,color,mat,id,instance,textured});
                });
            });
        }

        static Float half_value(UInt bits)
        {
            UInt exponent=(bits>>10u)&31u,mantissa=bits&1023u,sign=(bits&32768u)<<16u;
            Float value=ite(exponent==0u,cast<float>(mantissa)*5.960464477539063e-8f,
                as<float>(((exponent+112u)<<23u)|(mantissa<<13u)));
            return ite(sign!=0u,-value,value);
        }

        template<bool ReceiverOnly=false,typename F>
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
                auto decode=[&]{
                    surface<ReceiverOnly>(id,instance,p,d,materials,material_count,model,need_normal,[&](const Surface &s){fn(s,d,z);});
                };
                if(buffers.surface_attributes) {
                    auto a=(*static_cast<HitImage *>(buffers.surface_attributes))->read(xy);
                    if_((a.x==INVALID)|(a.y==0x7e017e01u),decode).else_([&]{
                        Float3 gn=normal(a.x),n=normal(q.w);
                        Float4 mat=make_float4(0.f,0.f,0.f,-1.f);
                        Float3 color=make_float3(0.f);
                        Float2 uv=make_float2(0.f);Bool textured=false;
                        if constexpr(!ReceiverOnly) {
                            UInt material=info->read(id/LANES).w;
                            if_(material<material_count,[&]{mat=materials->read(material);});
                            textured=model&(mat.w>=0.f)&(a.y!=0x7e007e00u);
                            if_(textured,[&]{uv=make_float2(half_value(a.y&65535u),half_value(a.y>>16u));});
                            if_(model&!textured,[&]{color=colors->read(instance).xyz();});
                        }
                        fn(Surface{p,n,gn,uv,color,mat,id,instance,textured},d,z);
                    });
                }else decode();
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
        std::vector<F4> boxes,triangle_boxes;
        std::vector<I4> nodes;
        Buffer<F4> bounds,triangle_bounds;
        Buffer<I4> metadata;
        U root = 0u;
        F3 lo, hi;
        float extent, spacing;
        std::vector<U> sky_cells;
        std::vector<F4> sky_points;
        Buffer<U> sky_grid;
        Buffer<F4> sky_positions;
        U sky_count = 0u;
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

        void sky_sample(F3 p, F3 n)
        {
            if (sky_points.size()/2u >= 262144u) return;
            auto cell = [&](float p, float origin) { return U(std::clamp(int(std::floor((p-origin)/spacing)),0,int(SKY_GRID)-1)); };
            U axis = std::abs(n.x)>=std::abs(n.y) && std::abs(n.x)>=std::abs(n.z)?0u:std::abs(n.y)>=std::abs(n.z)?1u:2u;
            U address = (((cell(p.z,lo.z)*SKY_GRID+cell(p.y,lo.y))*SKY_GRID+cell(p.x,lo.x))*6u)+axis*2u+(n[axis]<0.f);
            if (sky_cells[address] != INVALID) return;
            sky_cells[address] = U(sky_points.size()/2u);
            sky_points.push_back(luisa::make_float4(p.x,p.y,p.z,0.f));
            sky_points.push_back(luisa::make_float4(n.x,n.y,n.z,0.f));
        }

        Geometry(Device &gpu, Stream &stream, nanite_renderer *renderer, const std::vector<scene::Material> &materials)
        {
            const auto &binding = *renderer->generation->bindings;
            const auto &scene = *binding.scene;
            if (!scene.basic_resident_only)
                throw std::runtime_error("Cubemap requires Nanite's complete resident scene");
            lo = scene.lo; hi = scene.hi;
            auto size = hi-lo;
            extent = std::max({size.x,size.y,size.z,.01f});
            spacing = extent/float(SKY_GRID);
            sky_cells.resize(size_t(SKY_GRID)*SKY_GRID*SKY_GRID*6u, INVALID);
            std::vector<Item> placements, clusters;
            placements.reserve(scene.instance_count());
            uint64_t pairs = 0u;
            for (const auto &d:scene.basic_draws)
                if (!d.instances.empty() && d.cluster_level==0u)
                    pairs += uint64_t(d.instances.size())*d.cluster_count;
            uint64_t stride = std::max<uint64_t>(1u, (pairs+131071u)/131072u), sequence = 0u;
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
            for (const auto &d:scene.basic_draws)
            {
                if (d.instances.empty() || d.cluster_level != 0u) continue;
                clusters.clear(); clusters.reserve(d.cluster_count);
                for(U k=0u;k<d.cluster_count;++k) {
                    auto rec=scene.cluster_record(d,k);
                    U count=scene.cluster_information(d,k).x;
                    if(!count)continue;
                    U groups=(count+TRIANGLES_PER_BOX-1u)/TRIANGLES_PER_BOX;
                    bool sub=groups>1u&&triangle_boxes.size()+size_t(groups)*2u<=max_triangle_words;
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
                if(clusters.empty())continue;
                U blas=build(clusters,0u,clusters.size());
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
                for (U k=0u;k<d.cluster_count;++k)
                {
                    auto rec=scene.cluster_record(d,k);
                    U count=scene.cluster_information(d,k).x;
                    if (!count) continue;
                    bool sampled=false;
                    std::array<F3,3> v{};
                    for (U logical:d.instances)
                    {
                        if (sequence++%stride==0u && sky_points.size()/2u<262144u)
                        {
                            if (!sampled) { v=triangle(rec.x,rec.y,count/2u); sampled=true; }
                            auto a=point(scene,logical,v[0]),b=point(scene,logical,v[1]),c=point(scene,logical,v[2]);
                            auto n=cross_cpu(b-a,c-a);
                            float length=std::sqrt(dot_cpu(n,n));
                            if (length>1e-20f)
                            {
                                n=n/length;
                                auto p=(a+b+c)/3.f;
                                sky_sample(p,n); sky_sample(p,n*-1.f);
                            }
                        }
                    }
                    if (luminance<=0.f) continue;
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
            root=build(placements,0u,placements.size());
            if (total>0.)
            {
                light_count=4u;
                for (U j=0u;j<4u;++j)
                {
                    float scale=float(total/(4.*luminances[j]));
                    lights[j].flux=lights[j].flux*scale; lights[j].area=scale;
                }
            }
            sky_count=U(sky_points.size()/2u);
            const uint64_t extra=uint64_t(boxes.size()+triangle_boxes.size())*sizeof(F4)+uint64_t(nodes.size())*sizeof(I4)+
                uint64_t(sky_cells.size())*sizeof(U)+uint64_t(sky_points.size())*sizeof(F4);
            if(budget&&binding.vis.inventory.total<=budget&&extra>budget-binding.vis.inventory.total&&!triangle_boxes.empty()) {
                // Optional subcluster bounds may not prevent a resident scene
                // from loading. Invalidate only the BLAS leaf offsets.
                for(U i=0u;i<root;++i)if(nodes[i].z!=0u)nodes[i].w=INVALID;
                std::vector<F4>().swap(triangle_boxes);
            }
            if (budget && (binding.vis.inventory.total>budget ||
                uint64_t(boxes.size()+triangle_boxes.size())*sizeof(F4)+uint64_t(nodes.size())*sizeof(I4)+
                uint64_t(sky_cells.size())*sizeof(U)+uint64_t(sky_points.size())*sizeof(F4)>budget-binding.vis.inventory.total))
                throw std::runtime_error("Not enough free memory for Nanite cubemap traversal metadata");
            bounds=upload(gpu,stream,boxes);
            triangle_bounds=upload(gpu,stream,triangle_boxes);
            metadata=upload(gpu,stream,nodes);
            sky_grid=upload(gpu,stream,sky_cells);
            sky_positions=upload(gpu,stream,sky_points);
            std::fprintf(stderr,"[cubemap] %zu shared-geometry BVH nodes, %zu instances, %u sky receivers, %u emitter samples\n",nodes.size(),placements.size(),sky_count,light_count);
            std::fprintf(stderr,"[cubemap] %.2f MiB optional tight triangle-group bounds\n",double(triangle_boxes.size()*sizeof(F4))/1048576.);
            std::vector<F4>().swap(boxes); std::vector<F4>().swap(triangle_boxes); std::vector<I4>().swap(nodes);
            std::vector<U>().swap(sky_cells); std::vector<F4>().swap(sky_points);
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

        Bool box(const Ray &ray,UInt node,Float best) const
        {
            return ray.box(geometry.bounds->read(node*2u).xyz(),geometry.bounds->read(node*2u+1u).xyz(),best);
        }

        template<bool Any=false, typename Hint=std::nullptr_t>
        Hit trace(Float3 origin,Float3 direction,Float limit,UInt receiver,UInt instance,UInt2 hint,Hint fallback=nullptr) const
        {
            Hit hit{UInt(INVALID),UInt(INVALID),limit};
            UInt tested_id=INVALID,tested_slot=INVALID;
            auto triangle=[&](const Ray &ray,const Cluster &c,const Decoder::PositionChannels &p,UInt local,UInt id,UInt slot){
                if_(((id!=receiver)|(slot!=instance))&((id!=tested_id)|(slot!=tested_slot)),[&]{
                    Float t=ray.intersect(decoder.vertices(c,local,p),hit.distance);
                    if_(t<hit.distance,[&]{hit.distance=t;hit.id=id;hit.instance=slot;});
                });
            };
            if constexpr (!Any)
            {
                auto test_hint=[&](UInt2 candidate) {
                    decoder.triangle(candidate.x,candidate.y,[&](const Cluster &c,UInt local,UInt){
                        auto m=decoder.transform(candidate.y);
                        if_(abs(m.det)>1e-20f,[&]{
                            Float inverse_det=1.f/m.det;
                            Ray ray(m.local_point(origin,inverse_det),m.local_vector(direction,inverse_det));
                            triangle(ray,c,decoder.position_channels(c),local,candidate.x,candidate.y);
                        });
                    });
                };
                test_hint(hint);
                if constexpr (!std::is_same_v<Hint,std::nullptr_t>)
                    if_(hit.id==INVALID,[&]{test_hint(fallback());});
                tested_id=hit.id;tested_slot=hit.instance;
            }
            Ray world(origin,direction);
            UInt node=geometry.root,end=geometry.metadata->read(node).x;
            loop([&]{
                if_(node>=end,[&]{break_();});
                if constexpr (Any) if_(hit.id!=INVALID,[&]{break_();});
                auto meta=geometry.metadata->read(node);
                if_(box(world,node,hit.distance),[&]{
                    if_(meta.z==0u,[&]{node+=1u;}).else_([&]{
                        auto m=decoder.transform(meta.y);
                        if_(abs(m.det)>1e-20f,[&]{
                            Float inverse_det=1.f/m.det;
                            Ray ray(m.local_point(origin,inverse_det),m.local_vector(direction,inverse_det));
                            UInt local=meta.w,stop=geometry.metadata->read(local).x;
                            loop([&]{
                                if_(local>=stop,[&]{break_();});
                                if constexpr (Any) if_(hit.id!=INVALID,[&]{break_();});
                                auto leaf=geometry.metadata->read(local);
                                if_(box(ray,local,hit.distance),[&]{
                                    if_(leaf.z==0u,[&]{local+=1u;}).else_([&]{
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
                                                        triangle(ray,c,channels,t,leaf.y*LANES+t,meta.y);
                                                        if constexpr(Any)if_(hit.id!=INVALID,[&]{break_();});
                                                    }
                                                });
                                                if constexpr(Any)if_(hit.id!=INVALID,[&]{break_();});
                                            }
                                        });
                                        local=leaf.x;
                                    });
                                }).else_([&]{local=leaf.x;});
                            });
                        });
                        node=meta.x;
                    });
                }).else_([&]{node=meta.x;});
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

        Float3 color(const Surface &s,Float4 m,Bool model) const
        {
            Float3 result=s.color;
            if_(model,[&]{
                if (texture_count) if_(s.textured&(m.w>=0.f)&(m.w<float(texture_count)),[&]{
                    auto d=textures->read(cast<U>(m.w));
                    Float2 uv=make_float2(s.uv.x,1.f-s.uv.y);uv-=floor(uv);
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
                });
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
    Image _image, _exact, _preview_color, _sun;
    HitImage _cube;

    std::array<HitImage,2> _preview;
    luisa::compute::Buffer<luisa::float4> _sky;

    using CaptureShader = luisa::compute::Shader2D<F3,F3,F3,F3,U,U,U>;
    using SunShader = luisa::compute::Shader2D<F3,F3,F3,F3,U>;
    using SkyShader = luisa::compute::Shader1D<U>;
    using PreviewShader = luisa::compute::Shader2D<HitImage,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U,U>;
    using ResolveShader = luisa::compute::Shader2D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U>;
    using ExactShader = luisa::compute::Shader2D<Image,HitImage,F3,F3,F3,F3,F3,F3,F3,F3,F3,float,U,U,U,U,U>;
    CaptureShader _capture;
    SunShader _capture_sun;
    SkyShader _capture_sky;
    PreviewShader _trace_preview;
    ResolveShader _resolve;
    luisa::compute::Shader2D<Image,F3,F3,F3,F3,F3,F3,F3,F3,F3,U,U,U,U> _direct;
    ExactShader _trace_exact;
    luisa::compute::Shader2D<> _publish;
    luisa::compute::Event _done;
    bool _inflight=false, _history=false, _exact_valid=false, _turn=false;
    U _preview_index=0u, _faces=0u, _light_faces=0u, _cube_row=0u, _cube_atlas=INVALID;
    U _sun_rows=0u, _sky_samples=0u, _exact_rows=0u;
    F3 _probe, _sun_f{}, _sun_r{}, _sun_u{};
    F3 _history_eye{},_history_f{},_history_r{},_history_u{};
    float _azimuth=-1000.f, _elevation=-1000.f;
    float _radius, _bias;
    Clock::time_point _last_motion=Clock::now();
    std::optional<cubemap::Settings> _previous;

    struct Lighting
    {
        luisa::compute::Float3 sun,sky,f,r,u;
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

    luisa::compute::UInt2 hint(luisa::compute::Float3 p,luisa::compute::Float3 direction,luisa::compute::UInt faces)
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
        UInt2 result=make_uint2(INVALID);
        if_(face<faces,[&]{
            auto xy=cast<luisa::uint2>(clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u))));
            result=_cube->read(make_uint2(face*SIDE+xy.x,xy.y)).xy();
        });
        return result;
    }

    luisa::compute::Float sky_visibility(luisa::compute::Float3 p,luisa::compute::Float3 n)
    {
        using namespace luisa::compute;
        auto a=abs(n);
        UInt axis=ite((a.x>=a.y)&(a.x>=a.z),0u,ite(a.y>=a.z,1u,2u));
        UInt bin=axis*2u+ite(n[axis]<0.f,1u,0u);
        auto q=(p-cubemap::constant(_geometry.lo))/_geometry.spacing-.5f;
        auto cell=floor(q),frac=q-cell;
        Float sum=0.f,weight=0.f;
        for (U k=0u;k<8u;++k)
        {
            Int x=cast<int>(cell.x)+int(k&1u),y=cast<int>(cell.y)+int((k>>1u)&1u),z=cast<int>(cell.z)+int(k>>2u);
            constexpr U G=cubemap::SKY_GRID;
            if_((x>=0)&(y>=0)&(z>=0)&(x<int(G))&(y<int(G))&(z<int(G)),[&]{
                UInt address=((cast<U>(z)*G+cast<U>(y))*G+cast<U>(x))*6u+bin;
                UInt i=_geometry.sky_grid->read(address);
                if_(i!=INVALID,[&]{
                    auto probe=_sky->read(i);
                    Float agreement=dot(probe.xyz(),n);
                    if_(agreement>.7f,[&]{
                        auto delta=(p-_geometry.sky_positions->read(i*2u).xyz())/_geometry.spacing;
                        Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y)*(k&4u?frac.z:1.f-frac.z);
                        w*=agreement/(1.f+dot(delta,delta));
                        sum+=probe.w*w;weight+=w;
                    });
                });
            });
        }
        return ite(weight>1e-6f,sum/max(weight,1e-6f),1.f);
    }

    luisa::compute::Float sun_visibility(luisa::compute::Float3 p,luisa::compute::Float3 n,const Lighting &light)
    {
        using namespace luisa::compute;
        auto delta=p-cubemap::constant(_probe)+light.f*(2.f*_radius);
        auto uv=make_float2(dot(delta,light.r),-dot(delta,light.u))/_radius;
        auto pixel=(uv*.5f+.5f)*float(SUN_SIDE)-.5f;
        auto cell=floor(pixel+.5f);
        Float depth=dot(delta,light.f),den=dot(n,light.f);
        Float2 slopes=make_float2(0.f);
        if_(abs(den)>.02f,[&]{slopes=make_float2(-dot(n,light.r),dot(n,light.u))*(2.f*_radius/float(SUN_SIDE))/den;});
        Float result=0.f,weights=0.f;
        for (int j=-1;j<=1;++j) for (int i=-1;i<=1;++i)
        {
            Float2 q=cell+make_float2(float(i),float(j));
            Float2 offset=q-pixel;
            Float w=max(0.f,1.5f-abs(offset.x))*max(0.f,1.5f-abs(offset.y));
            Float v=1.f;
            if_((q.x>=0.f)&(q.y>=0.f)&(q.x<float(SUN_SIDE))&(q.y<float(SUN_SIDE)),[&]{
                Float stored=_sun->read(cast<luisa::uint2>(q)).x;
                v=ite(depth+dot(offset,slopes)<=stored+3.f*_bias,1.f,0.f);
            });
            result+=w*v;weights+=w;
        }
        return result/max(weights,1e-6f);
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
        Float3 incoming=lights.sky;
        if_((lights.flags&2u)!=0u,[&]{incoming*=sky_visibility(surface.position,surface.geometric);});
        if_((lights.flags&1u)!=0u,[&]{
            Float cosine=max(dot(surface.normal,-lights.f),0.f);
            if_((cosine>0.f)&(dot(surface.geometric,-lights.f)>0.f),[&]{
                incoming+=lights.sun*(cosine*sun_visibility(surface.position,surface.geometric,lights)/cubemap::PI);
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
            result=_materials.color(surface,mat,lights.model)*incoming;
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

    luisa::compute::Float3 reflection(const cubemap::Surface &s,luisa::compute::Float3 ray,const Lighting &lights,
        luisa::compute::UInt2 candidate,cubemap::Hit &hit)
    {
        using namespace luisa::compute;
        Float3 result=lights.sky;
        auto direction=reflected_direction(s,ray);
        Float eps=max(1e-5f,1e-6f*max(abs(s.position.x),max(abs(s.position.y),abs(s.position.z))));
        auto origin=s.position+s.geometric*eps;
        if_(dot(direction,s.geometric)>0.f,[&]{
            auto q=_tracer.trace(origin,direction,Float(1e30f),s.id,s.instance,candidate,
                [&]{return hint(s.position,direction,lights.faces);});
            hit.id=q.id;hit.instance=q.instance;hit.distance=q.distance;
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
        Float3 rgb=lights.sky;
        Bool need_normal=((lights.flags&1u)!=0u)|(lights.lights!=0u);
        if constexpr(Reflective)need_normal=need_normal|(mirror>0.f);
        _decoder.primary(xy,eye,f,r,u,_materials.data,_materials.count,lights.model,need_normal,[&](const cubemap::Surface &s,Float3 ray,Float z){
            auto emission=s.material_data.xyz();
            Float3 direct=make_float3(0.f);
            if_(mirror!=1.f,[&]{direct=diffuse(s,lights);});
            rgb=emission+direct;
            if constexpr(Reflective) if_(mirror>0.f,[&]{
                Float fresnel=fresnel_weight(s,ray,mirror);
                Float3 reflected=lights.sky;
                if constexpr(Interactive) {
                    if_(fresnel>cubemap::PREVIEW_MIN_FRESNEL,[&]{
                        Float w=clamp((fresnel-cubemap::PREVIEW_MIN_FRESNEL)/
                            (cubemap::PREVIEW_FULL_FRESNEL-cubemap::PREVIEW_MIN_FRESNEL),0.f,1.f);
                        reflected=lights.sky+(reflect(s,ray,z)-lights.sky)*w;
                    });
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
            auto hit=_tracer.trace(eye+d*offset,d,Float(1e30f),UInt(INVALID),UInt(INVALID),make_uint2(INVALID));
            _cube->write(make_uint2(face*SIDE+xy.x,atlas*SIDE+xy.y),make_uint4(hit.id,hit.instance,as<U>(hit.distance+offset),0u));
        });
        _capture_sun=gpu.compile<2>([&](Float3 eye,Float3 f,Float3 r,Float3 u,UInt row){
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            auto uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)*(2.f/float(SUN_SIDE))-1.f;
            auto origin=eye+(r*uv.x-u*uv.y)*_radius;
            auto hit=_tracer.trace(origin,f,Float(1e30f),UInt(INVALID),UInt(INVALID),make_uint2(INVALID));
            _sun->write(xy,make_float4(hit.distance,0.f,0.f,0.f));
        });
        _capture_sky=gpu.compile<1>([&](UInt start){
            UInt i=start+dispatch_id().x;
            auto p=_geometry.sky_positions->read(i*2u).xyz(),n=_geometry.sky_positions->read(i*2u+1u).xyz();
            auto t=normalize(cross(ite(abs(n.y)>.9f,make_float3(1.f,0.f,0.f),make_float3(0.f,1.f,0.f)),n));
            auto b=cross(n,t);
            Float visible=0.f;
            for (auto k:dynamic_range(cubemap::SKY_SPP))
            {
                Float q=(cast<float>(k)+.5f)/float(cubemap::SKY_SPP);
                Float phi=cast<float>(k)*2.39996323f;
                auto d=normalize(t*(sqrt(q)*cos(phi))+b*(sqrt(q)*sin(phi))+n*sqrt(1.f-q));
                auto hit=_tracer.trace<true>(p+n*_bias,d,Float(1e30f),UInt(INVALID),UInt(INVALID),make_uint2(INVALID));
                visible+=ite(hit.id==INVALID,1.f,0.f);
            }
            _sky->write(i,make_float4(n,visible/float(cubemap::SKY_SPP)));
        });
        _trace_preview=gpu.compile<2>([&](ImageUInt previous,ImageUInt current,
            Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sky,Float3 sf,Float3 sr,Float3 su,
            Float3 old_eye,Float3 old_f,Float3 old_r,Float3 old_u,Float mirror,
            UInt flags,UInt faces,UInt lights,UInt model,UInt history){
            set_block_size(8u,8u);
            auto cell=dispatch_id().xy();
            auto xy=min(cell*STEP+STEP/2u,make_uint2(_decoder.buffers.width-1u,_decoder.buffers.height-1u));
            Lighting lighting{sun,sky,sf,sr,su,flags,faces,lights,model!=0u};
            Float3 rgb=sky;Float encoded=0.f,z=1e30f;
            UInt receiver=INVALID;
            cubemap::Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
            _decoder.primary<true>(xy,eye,f,r,u,_materials.data,_materials.count,lighting.model,Bool(true),[&](const cubemap::Surface &s,Float3 ray,Float depth){
                receiver=s.instance;z=depth;
                auto n=clamp(s.normal*.5f+.5f,make_float3(0.f),make_float3(1.f))*255.f+.5f;
                encoded=cast<float>(1u+cast<U>(n.x)+(cast<U>(n.y)<<8u)+(cast<U>(n.z)<<16u));
                if_(fresnel_weight(s,ray,mirror)>cubemap::PREVIEW_MIN_FRESNEL,[&]{
                UInt2 candidate=make_uint2(INVALID);
                if_(history!=0u,[&]{
                    auto delta=s.position-old_eye;
                    Float old_z=dot(delta,old_f);
                    if_(old_z>1e-6f,[&]{
                        auto uv=make_float2(dot(delta,old_r),-dot(delta,old_u))*(.5f/old_z)+.5f;
                        if_((uv.x>=0.f)&(uv.y>=0.f)&(uv.x<1.f)&(uv.y<1.f),[&]{
                            auto old_xy=cast<luisa::uint2>(uv*make_float2(float(_decoder.buffers.width),float(_decoder.buffers.height)));
                            candidate=previous.read(old_xy/STEP).xy();
                        });
                    });
                    if_(candidate.x==INVALID,[&]{candidate=previous.read(cell).xy();});
                });
                rgb=reflection(s,ray,lighting,candidate,hit);
                });
            });
            current.write(cell,make_uint4(hit.id,hit.instance,receiver,as<U>(z)));
            _preview_color->write(cell,make_float4(rgb,encoded));
        });
        _direct=gpu.compile<2>([&](ImageFloat output,Float3 eye,Float3 f,Float3 r,Float3 u,
            Float3 sun,Float3 sky,Float3 sf,Float3 sr,Float3 su,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            Lighting lighting{sun,sky,sf,sr,su,flags,faces,lights,model!=0u};
            auto xy=dispatch_id().xy();
            // With no diffuse source there is no reason to reconstruct
            // a surface just to read the authored material emission.
            if_(((flags&1u)==0u)&(lights==0u)&(sky.x==0.f)&(sky.y==0.f)&(sky.z==0.f),[&]{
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
            Float3 sun,Float3 sky,Float3 sf,Float3 sr,Float3 su,Float mirror,UInt flags,UInt faces,UInt lights,UInt model){
            set_block_size(8u,8u);
            auto xy=dispatch_id().xy();
            Lighting lighting{sun,sky,sf,sr,su,flags,faces,lights,model!=0u};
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
                return ite(total>1e-6f,sum/max(total,1e-6f),
                    ite(fallback_weight>1e-6f,fallback/max(fallback_weight,1e-6f),lighting.sky));
            });
        });
        _trace_exact=gpu.compile<2>([&](ImageFloat output,ImageUInt samples,
            Float3 eye,Float3 f,Float3 r,Float3 u,Float3 sun,Float3 sky,Float3 sf,Float3 sr,Float3 su,
            Float mirror,UInt flags,UInt faces,UInt lights,UInt model,UInt row){
            set_block_size(8u,8u);
            auto xy=dispatch_id().xy()+make_uint2(0u,row);
            Lighting lighting{sun,sky,sf,sr,su,flags,faces,lights,model!=0u};
            shade(output,xy,eye,f,r,u,mirror,lighting,[&](const cubemap::Surface &s,Float3 ray,Float){
                cubemap::Hit hit{UInt(INVALID),UInt(INVALID),Float(1e30f)};
                return reflection(s,ray,lighting,samples.read(xy/STEP).xy(),hit);
            });
        });
        _publish=gpu.compile<2>([&]{
            auto xy=dispatch_id().xy();_image->write(xy,_exact->read(xy));
        });
        if(gpu.query("vk_timeline_active")=="1"){
            auto label=[&](const char *name,uint64_t handle){
                std::string q="vk_timeline_label:shader:"+std::to_string(handle)+":"+name;
                (void)gpu.query(luisa::string_view{q});
            };
            label("CubemapPreview4x4",_trace_preview.handle());
            label("CubemapResolve",_resolve.handle());
            label("CubemapDirect",_direct.handle());
            label("CubemapIdleExact",_trace_exact.handle());
            label("CubemapPublish",_publish.handle());
            label("CubemapBake",_capture.handle());
            label("CubemapSunBake",_capture_sun.handle());
            label("CubemapSkyBake",_capture_sky.handle());
        }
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
        if (settings.sky_enabled && settings.environment>0.f && _sky_samples<_geometry.sky_count)
        {
            U count=std::min(128u,_geometry.sky_count-_sky_samples);
            stream<<_capture_sky(_sky_samples).dispatch(count);
            _sky_samples+=count;dirty|=_sky_samples==_geometry.sky_count;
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
        _decoder.prepare_cache(gpu,stream,renderer);
        // Display-ready output, with the original tonemap applied in shade().
        _image=gpu.create_image<float>(PixelStorage::BYTE4,size);
        _exact=gpu.create_image<float>(PixelStorage::BYTE4,size);
        _preview_color=gpu.create_image<float>(PixelStorage::FLOAT4,grid);
        for (auto &v:_preview)v=gpu.create_image<U>(PixelStorage::INT4,grid);
        _cube=gpu.create_image<U>(PixelStorage::INT4,luisa::make_uint2(6u*SIDE,(1u+_geometry.light_count)*SIDE));
        _sun=gpu.create_image<float>(PixelStorage::FLOAT1,luisa::make_uint2(SUN_SIDE));
        _sky=gpu.create_buffer<luisa::float4>(std::max(1u,_geometry.sky_count));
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
        return {_faces,_light_faces,_geometry.light_count*6u,_sun_rows,_sky_samples,_geometry.sky_count,
            _exact_rows,_decoder.buffers.height,Clock::now()-_last_motion<std::chrono::milliseconds(160),!_exact_valid};
    }

    bool render(luisa::compute::Stream &stream,const nanite_camera &camera,bool visibility_changed,bool profile=false)
    {
        auto now=Clock::now();
        auto stamp=now;
        auto checkpoint=[&](double &ms){
            if(profile){
                stream.synchronize();
                auto t=Clock::now();
                ms=std::chrono::duration<double,std::milli>(t-stamp).count();
                stamp=t;
            }
        };
        double preview_ms=0.,resolve_ms=0.;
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
        auto sky=color(settings.sky_color)*(settings.sky_enabled?settings.environment:0.f);
        auto flags=[&]{return U(settings.sun_enabled && settings.sun_strength>0.f && _sun_rows==SUN_SIDE)|
            U(settings.sky_enabled && settings.environment>0.f && _geometry.sky_count && _sky_samples==_geometry.sky_count)*2u;};

        if (dirty)
        {
            _exact_valid=settings.reflectivity<=0.f;_exact_rows=0u;
        }
        bool published=false;
        if (settled && !_inflight && !dirty && !_exact_valid && _exact_rows==size.y)
        {
            stream<<_publish().dispatch(size);
            _exact_valid=true;published=true;
        }

        bool submitted=false;
        if (settled && !_inflight)
        {
            if (_turn || _exact_valid || dirty)submitted=bake(stream,dirty);
            if (!submitted && !dirty && !_exact_valid && _exact_rows<size.y)
            {
                U rows=std::min(std::max(1u,size.y/32u),size.y-_exact_rows);
                stream<<_trace_exact(_exact,_preview[_preview_index],eye,f,r,u,sun,sky,_sun_f,_sun_r,_sun_u,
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
        _previous=settings;_exact_rows=0u;_exact_valid=settings.reflectivity<=0.f;
        if(settings.reflectivity<=0.f) {
            stream<<_direct(_image,eye,f,r,u,sun,sky,_sun_f,_sun_r,_sun_u,
                flags(),_faces,_light_faces/6u,U(settings.model_materials)).dispatch(size);
            checkpoint(resolve_ms);
            if(profile)std::fprintf(stderr,"[moving-shading] direct %.3f ms | no reflections\n",resolve_ms);
            return true;
        }
        if (settings.reflectivity>0.f)
        {
            U next=_preview_index^1u;
            stream<<_trace_preview(_preview[_preview_index],_preview[next],eye,f,r,u,sun,sky,_sun_f,_sun_r,_sun_u,
                _history_eye,_history_f,_history_r,_history_u,settings.reflectivity,
                flags(),_faces,_light_faces/6u,U(settings.model_materials),U(_history)).dispatch(_preview_color.size());
            _history_eye=eye;_history_f=f;
            _history_r=r/cubemap::dot_cpu(r,r);
            _history_u=u/cubemap::dot_cpu(u,u);
            _preview_index=next;_history=true;
        }
        checkpoint(preview_ms);
        stream<<_resolve(_image,_preview[_preview_index],eye,f,r,u,sun,sky,_sun_f,_sun_r,_sun_u,
            settings.reflectivity,flags(),_faces,_light_faces/6u,U(settings.model_materials)).dispatch(size);
        checkpoint(resolve_ms);
        if(profile)std::fprintf(stderr,"[moving-shading] preview %.3f ms | resolve %.3f ms | repair disabled (exact idle)\n",preview_ms,resolve_ms);
        return true;
    }
};
