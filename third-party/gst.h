#pragma once
// GST: bounded, deterministic projected-footprint diffuse transport.
// Source triangles are streamed from the actual scene. No scene assets, ray
// tracing, temporal history or external transport files are required.
// This P0 spatial/angular quadrature backend is an approximation to the exact
// polygon-integrated GST research solver, not a port of its exact construction.
#include <luisa/luisa-compute.h>
#include <luisa/dsl/syntax.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gst {
namespace lc = luisa::compute;
using luisa::float4;
using luisa::float2;
using luisa::uint4;
using luisa::make_float4;
using luisa::make_float2;
using luisa::make_uint4;
constexpr uint32_t invalid = UINT32_MAX;
constexpr double pi = 3.14159265358979323846;

struct V {
    double x{}, y{}, z{};
    V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
    V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
    V operator*(double s) const { return {x*s,y*s,z*s}; }
};
inline double dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
inline V unit(V a) { return a*(1./std::sqrt(std::max(dot(a,a),1.e-300))); }
inline bool finite(V a) { return std::isfinite(a.x)&&std::isfinite(a.y)&&std::isfinite(a.z); }
inline float4 vec4(V a,float w=0.f) { return make_float4(float(a.x),float(a.y),float(a.z),w); }
inline V sun_direction() { return unit({.55,.9,.35}); }

struct Material {
    float4 rho=make_float4(.7f,.7f,.7f,0.f);
    float4 emission=make_float4(0.f);
};
struct Triangle { V a,b,c; uint32_t material=invalid; };
struct Config {
    uint32_t cells=32, footprint=96, shadow=256, layers=32;
    uint32_t max_patches=24576, max_pairs=600000;
    uint32_t angular_order=2;
};
struct Stats {
    uint64_t triangles=0, samples=0, overflow_columns=0, dropped_pairs=0, dropped_patches=0;
    uint32_t directions=0, patches=0, coefficients=0;
    double max_row=0.;
};
inline uint32_t hash(uint32_t key,uint32_t material) {
    uint32_t h=key^(material*0x9e3779b9u);h^=h>>16;h*=0x7feb352du;
    h^=h>>15;h*=0x846ca68bu;return h^(h>>16);
}
inline uint32_t axis(V n) {
    double x=std::abs(n.x),y=std::abs(n.y),z=std::abs(n.z);
    if(x>=y&&x>=z)return n.x>=0?0u:1u;
    if(y>=z)return n.y>=0?2u:3u;
    return n.z>=0?4u:5u;
}
struct Projection {
    V center,u,v,d;
    double x0{},y0{},dx{},dy{};
    uint32_t size{};
    V project(V p) const {
        p=p-center; return {dot(p,u),dot(p,v),dot(p,d)};
    }
};
struct Patch { uint32_t key,material; double area=0.,sky=0.,sun=0.; };

struct Transport {
    Config cfg;
    Stats stats;
    V lo,hi,center;
    double cell{};
    std::vector<Material> materials;
    std::vector<Patch> patches;
    std::vector<uint4> table;
    std::vector<uint32_t> row,col;
    std::vector<float> value;
    std::vector<float4> rho,emission,source_rho,source_emission;
    std::vector<float2> injection;
    std::vector<float> shadow_depth;
    Projection shadow_projection;

    const Material &material(uint32_t id) const {
        return materials[id<materials.size()-1?id:materials.size()-1];
    }
    uint32_t key(V p,uint32_t face) const {
        auto q=[&](double v,double low) {
            return uint32_t(std::clamp(std::floor((v-low)/cell),0.,double(cfg.cells-1)));
        };
        return q(p.x,lo.x)|(q(p.y,lo.y)<<6u)|(q(p.z,lo.z)<<12u)|(face<<18u);
    }
    Projection projection(V d,uint32_t size) const {
        Projection p; p.center=center;p.d=unit(d);p.size=size;
        p.u=unit(cross(std::abs(p.d.y)<.9?V{0,1,0}:V{1,0,0},p.d));
        p.v=cross(p.d,p.u);
        double x1=-1.e300,y1=-1.e300;p.x0=p.y0=1.e300;
        for(uint32_t k=0;k<8;++k){
            V a=p.project({k&1?hi.x:lo.x,k&2?hi.y:lo.y,k&4?hi.z:lo.z});
            p.x0=std::min(p.x0,a.x);x1=std::max(x1,a.x);
            p.y0=std::min(p.y0,a.y);y1=std::max(y1,a.y);
        }
        const double pad=cell*1.e-4;
        p.x0-=pad;p.y0-=pad;x1+=pad;y1+=pad;
        p.dx=(x1-p.x0)/size;p.dy=(y1-p.y0)/size;
        return p;
    }
    // A deterministic area quadrature over projected pixel footprints. Each
    // column retains all depth layers up to its cap; overflowing columns are
    // excluded rather than inventing unobstructed paths.
    template<class Visit,class HitFn>
    void raster(const Projection &p,const Visit &visit,HitFn &&hit) const {
        visit([&](const Triangle &t) {
            V n=cross(t.b-t.a,t.c-t.a);
            const double n2=dot(n,n);
            if(!finite(t.a)||!finite(t.b)||!finite(t.c)||!std::isfinite(n2)||n2<1.e-30)return;
            n=unit(n);
            const double facing=dot(n,p.d);
            if(std::abs(facing)<1.e-10)return;
            V a=p.project(t.a),b=p.project(t.b),c=p.project(t.c);
            const double abx=b.x-a.x,aby=b.y-a.y,acx=c.x-a.x,acy=c.y-a.y;
            const double det=abx*acy-aby*acx;
            if(std::abs(det)<1.e-30)return;
            const auto low=[&](double q,double origin,double step){
                return int(std::clamp(std::ceil((q-origin)/step-.5),0.,double(p.size)));
            };
            const auto high=[&](double q,double origin,double step){
                return int(std::clamp(std::floor((q-origin)/step-.5),-1.,double(p.size-1)));
            };
            int x0=low(std::min({a.x,b.x,c.x}),p.x0,p.dx);
            int x1=high(std::max({a.x,b.x,c.x}),p.x0,p.dx);
            int y0=low(std::min({a.y,b.y,c.y}),p.y0,p.dy);
            int y1=high(std::max({a.y,b.y,c.y}),p.y0,p.dy);
            const uint32_t f=axis(n);
            for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
                double px=p.x0+(x+.5)*p.dx,py=p.y0+(y+.5)*p.dy;
                double u=((px-a.x)*acy-(py-a.y)*acx)/det;
                double v=(abx*(py-a.y)-aby*(px-a.x))/det;
                if(u<-1.e-9||v<-1.e-9||u+v>1.+1.e-9)continue;
                double z=a.z+u*(b.z-a.z)+v*(c.z-a.z);
                V world=p.center+p.u*px+p.v*py+p.d*z;
                hit(uint32_t(y)*p.size+uint32_t(x),float(z),key(world,f),t.material,facing>0.);
            }
        });
    }
    template<class Visit>
    static Transport build(V low,V high,std::vector<Material> mats,const Visit &visit,Config config={}) {
        Transport t;t.cfg=config;t.lo=low;t.hi=high;t.center=(low+high)*.5;
        if(!finite(low)||!finite(high)||high.x<low.x||high.y<low.y||high.z<low.z)
            throw std::runtime_error("GST invalid scene bounds");
        if(config.cells<2||config.cells>64||config.footprint<8||config.footprint>256||
           config.shadow<8||config.shadow>1024||config.layers<2||config.layers>64||
           config.max_patches<1||config.max_patches>65535||config.max_pairs<1||
           config.max_pairs>2000000||config.angular_order!=2)
            throw std::runtime_error("GST invalid transport limits");
        t.cell=std::max({high.x-low.x,high.y-low.y,high.z-low.z,1.e-4})/config.cells;
        t.materials=std::move(mats);t.materials.emplace_back();
        std::unordered_map<uint64_t,uint32_t> ids;
        std::unordered_map<uint64_t,double> edges;
        ids.reserve(config.max_patches);
        edges.reserve(std::min(config.max_pairs,100000u));
        auto get_patch=[&](uint32_t key,uint32_t m) {
            const uint64_t k=(uint64_t(m)<<32)|key;
            auto it=ids.find(k);if(it!=ids.end())return it->second;
            if(t.patches.size()>=config.max_patches){++t.stats.dropped_patches;return invalid;}
            uint32_t i=uint32_t(t.patches.size());
            ids.emplace(k,i);t.patches.push_back({key,m});return i;
        };
        auto exchange=[&](uint32_t a,uint32_t b,double w) {
            if(a==invalid||b==invalid)return;
            if(a>b)std::swap(a,b);
            uint64_t k=(uint64_t(a)<<32)|b;
            auto it=edges.find(k);
            if(it==edges.end()){
                if(edges.size()>=config.max_pairs){++t.stats.dropped_pairs;return;}
                it=edges.emplace(k,0.).first;
            }
            it->second+=a==b?2.*w:w;
        };
        visit([&](const Triangle &){++t.stats.triangles;});
        struct Hit {float z;uint32_t key,material;bool front;};
        size_t pixels=size_t(config.footprint)*config.footprint;
        std::vector<Hit> hits(pixels*config.layers);
        std::vector<uint8_t> counts(pixels),overflow(pixels);
        const double q=1./std::sqrt(3.);
        // Three positive cube charts cover the unoriented hemisphere. Two-point
        // Gauss quadrature per slope; the Jacobian maps slope to solid angle.
        for(int chart=0;chart<3;++chart)for(double a:{-q,q})for(double b:{-q,q}){
            V d=chart==0?V{1,a,b}:chart==1?V{a,1,b}:V{a,b,1};
            auto p=t.projection(d,config.footprint);
            const double w=p.dx*p.dy/(pi*std::pow(1.+a*a+b*b,1.5));
            std::fill(counts.begin(),counts.end(),0);std::fill(overflow.begin(),overflow.end(),0);
            t.raster(p,visit,[&](uint32_t px,float z,uint32_t key,uint32_t m,bool f){
                if(overflow[px])return;
                auto &n=counts[px];
                if(n==config.layers){overflow[px]=1;return;}
                hits[size_t(px)*config.layers+n++]={z,key,m,f};
            });
            for(size_t px=0;px<pixels;++px){
                if(overflow[px]){++t.stats.overflow_columns;continue;}
                auto *h=hits.data()+px*config.layers;
                uint32_t n=counts[px];if(!n)continue;
                std::sort(h,h+n,[](const Hit &a,const Hit &b){
                    if(a.z!=b.z)return a.z<b.z;
                    if(a.material!=b.material)return a.material<b.material;
                    return a.key<b.key;
                });
                // Shared coplanar edges may be sampled twice; collapse identical
                // oriented surface hits without merging separated depth layers.
                uint32_t k=0;
                for(uint32_t j=0;j<n;++j){
                    if(k&&std::abs(double(h[j].z)-h[k-1].z)<t.cell*1.e-7&&
                       h[j].key==h[k-1].key&&h[j].material==h[k-1].material&&
                       h[j].front==h[k-1].front)continue;
                    h[k++]=h[j];
                }
                n=k;
                std::array<uint32_t,64> patch{};
                for(uint32_t j=0;j<n;++j){
                    patch[j]=get_patch(h[j].key,h[j].material);
                    if(patch[j]!=invalid)t.patches[patch[j]].area+=w;
                    ++t.stats.samples;
                }
                for(uint32_t j=0;j+1<n;++j)
                    if(h[j].front&&!h[j+1].front&&double(h[j+1].z)-h[j].z>t.cell*1.e-7)
                        exchange(patch[j],patch[j+1],w);
                if(!h[0].front&&patch[0]!=invalid)t.patches[patch[0]].sky+=w;
                if(h[n-1].front&&patch[n-1]!=invalid)t.patches[patch[n-1]].sky+=w;
            }
            ++t.stats.directions;
            std::fprintf(stderr,"GST: projected direction %u/12, %zu patches\n",t.stats.directions,t.patches.size());
        }
        // One independent light-direction depth sweep provides direct shadows.
        // The same nearest-surface samples inject the sunlight into GST.
        t.shadow_projection=t.projection(sun_direction(),config.shadow);
        auto &sp=t.shadow_projection;
        const size_t sn=size_t(sp.size)*sp.size;
        t.shadow_depth.assign(sn,-std::numeric_limits<float>::max());
        std::vector<Hit> top(sn);
        t.raster(sp,visit,[&](uint32_t px,float z,uint32_t key,uint32_t m,bool f){
            if(z>t.shadow_depth[px]){
                t.shadow_depth[px]=z;top[px]={z,key,m,f};
            }
        });
        for(size_t i=0;i<sn;++i)
            if(t.shadow_depth[i]>-std::numeric_limits<float>::max()&&top[i].front){
                auto it=ids.find((uint64_t(top[i].material)<<32)|top[i].key);
                if(it!=ids.end())t.patches[it->second].sun+=sp.dx*sp.dy/pi;
            }
        if(t.patches.empty()){
            // A geometry/coverage failure must not masquerade as working GI.
            throw std::runtime_error("GST: no resolved surface footprints in imported scene");
        }
        const uint32_t n=uint32_t(t.patches.size());
        t.row.assign(size_t(n)+1,0);
        std::vector<std::pair<uint64_t,double>> sorted(edges.begin(),edges.end());
        std::sort(sorted.begin(),sorted.end(),[](auto &a,auto &b){return a.first<b.first;});
        for(auto [k,w]:sorted){uint32_t a=uint32_t(k>>32),b=uint32_t(k);++t.row[a+1];if(a!=b)++t.row[b+1];}
        for(uint32_t i=0;i<n;++i)t.row[i+1]+=t.row[i];
        t.col.resize(t.row.back());t.value.resize(t.row.back());auto next=t.row;
        auto put=[&](uint32_t a,uint32_t b,double w){
            uint32_t i=next[a]++;t.col[i]=b;t.value[i]=float(w/std::max(t.patches[a].area,1.e-30));
        };
        for(auto [k,w]:sorted){uint32_t a=uint32_t(k>>32),b=uint32_t(k);put(a,b,w);if(a!=b)put(b,a,w);}
        for(uint32_t i=0;i<n;++i){
            const auto &p=t.patches[i];const auto &m=t.material(p.material);
            t.rho.push_back(m.rho);t.emission.push_back(m.emission);
            double sky=std::clamp(p.sky/std::max(p.area,1.e-30),0.,1.);
            double sun=std::clamp(p.sun/std::max(p.area,1.e-30),0.,1./pi);
            double sum=sky;for(uint32_t j=t.row[i];j<t.row[i+1];++j)sum+=t.value[j];
            t.stats.max_row=std::max(t.stats.max_row,sum);
            if(sum>1.00001)throw std::runtime_error("GST nonconservative footprint row");
            t.injection.push_back(make_float2(float(sun),float(sky)));
        }
        for(const auto &m:t.materials){t.source_rho.push_back(m.rho);t.source_emission.push_back(m.emission);}
        uint32_t size=1;while(size<n*2u)size*=2u;
        t.table.assign(size,make_uint4(0u));
        for(uint32_t i=0;i<n;++i){
            auto &p=t.patches[i];uint32_t j=hash(p.key,p.material)&(size-1);
            while(t.table[j].z)j=(j+1)&(size-1);
            t.table[j]=make_uint4(p.key,p.material,i+1,0u);
        }
        t.stats.patches=n;t.stats.coefficients=t.row.back();
        std::fprintf(stderr,"GST: %llu source triangles, %u patches, %u exchange coefficients, row max %.6f; overflow columns %llu, dropped pairs %llu, dropped patches %llu\n",
            (unsigned long long)t.stats.triangles,n,t.stats.coefficients,t.stats.max_row,
            (unsigned long long)t.stats.overflow_columns,(unsigned long long)t.stats.dropped_pairs,
            (unsigned long long)t.stats.dropped_patches);
        return t;
    }
};

class Gpu {
    lc::Device &gpu_;lc::Stream &stream_;
    uint32_t n_,mask_,cells_,materials_,shadow_size_;
    float4 lo_,shadow_center_,shadow_u_,shadow_v_,shadow_d_,shadow_rect_;
    float shadow_bias_;
    size_t bytes_=0;
    lc::Buffer<uint4> table_;
    lc::Buffer<uint32_t> row_,col_;
    lc::Buffer<float> value_,shadow_;
    lc::Buffer<float2> injection_;
    lc::Buffer<float4> rho_,emission_,source_rho_,source_emission_,b_[2],response_[3];
    template<class T> lc::Buffer<T> upload(const std::vector<T> &src){
        auto b=gpu_.create_buffer<T>(std::max<size_t>(1,src.size()));
        bytes_+=std::max<size_t>(1,src.size())*sizeof(T);
        if(!src.empty())stream_<<b.copy_from(src.data())<<lc::synchronize();
        return b;
    }
    template<class T> lc::Buffer<T> alloc(size_t n){
        bytes_+=n*sizeof(T);return gpu_.create_buffer<T>(n);
    }
    template<class T> void release(lc::Buffer<T> &b){
        bytes_-=b.size()*sizeof(T);b=lc::Buffer<T>{};
    }
    lc::Float4 source(lc::UInt i,lc::UInt mode) const {
        using namespace lc;
        Float4 r=rho_->read(i);Float2 f=injection_->read(i);
        Float4 s=r*f.x;
        if_(mode==1u,[&]{s=r*f.y;});
        if_(mode==2u,[&]{s=emission_->read(i);});
        return s;
    }
public:
    Stats stats;
    Gpu(lc::Device &gpu,lc::Stream &stream,const Transport &t)
        :gpu_(gpu),stream_(stream),n_(t.stats.patches),mask_(uint32_t(t.table.size()-1)),
         cells_(t.cfg.cells),materials_(uint32_t(t.source_rho.size())),shadow_size_(t.cfg.shadow),
         lo_(vec4(t.lo,float(1./t.cell))),
         shadow_center_(vec4(t.shadow_projection.center)),shadow_u_(vec4(t.shadow_projection.u)),
         shadow_v_(vec4(t.shadow_projection.v)),shadow_d_(vec4(t.shadow_projection.d)),
         shadow_rect_(make_float4(float(t.shadow_projection.x0),float(t.shadow_projection.y0),
            float(1./t.shadow_projection.dx),float(1./t.shadow_projection.dy))),
         shadow_bias_(float(std::max(t.shadow_projection.dx,t.shadow_projection.dy)*.035)),
         stats(t.stats) {
        using namespace lc;
        table_=upload(t.table);row_=upload(t.row);col_=upload(t.col);value_=upload(t.value);
        injection_=upload(t.injection);rho_=upload(t.rho);emission_=upload(t.emission);
        source_rho_=upload(t.source_rho);source_emission_=upload(t.source_emission);shadow_=upload(t.shadow_depth);
        for(auto &b:b_)b=alloc<float4>(n_);
        for(auto &b:response_)b=alloc<float4>(n_);
        // The P0 nonnegative basis has diagonal area mass. For fixed reflectance
        // transport is linear, so independently solve unit sun, sky and imported
        // emission responses once, then combine them in the image shader.
        auto prepare=gpu_.compile<1>([&](UInt mode){
            UInt i=dispatch_id().x;b_[0]->write(i,source(i,mode));
        });
        std::array<Shader1D<uint32_t>,2> step;
        for(uint32_t a=0;a<2;++a){
            uint32_t c=1-a;
            step[a]=gpu_.compile<1>([&,a,c](UInt mode){
                UInt i=dispatch_id().x;Float4 sum=lc::make_float4(0.f);
                for(auto j:lc::dynamic_range(row_->read(i),row_->read(i+1u)))
                    sum+=b_[a]->read(col_->read(j))*value_->read(j);
                b_[c]->write(i,source(i,mode)+rho_->read(i)*sum);
            });
        }
        auto finish=gpu_.compile<1>([&](UInt mode,UInt parity){
            UInt i=dispatch_id().x;Float4 b=b_[0]->read(i);
            if_(parity!=0u,[&]{b=b_[1]->read(i);});
            Float4 r=max(b-source(i,mode),lc::make_float4(0.f));
            if_(mode==0u,[&]{response_[0]->write(i,r);});
            if_(mode==1u,[&]{response_[1]->write(i,r);});
            if_(mode==2u,[&]{response_[2]->write(i,r);});
        });
        for(uint32_t mode=0;mode<3;++mode){
            uint32_t iterations=mode==2?6u:5u;
            stream_<<prepare(mode).dispatch(n_);
            for(uint32_t j=0;j<iterations;++j)stream_<<step[j%2](mode).dispatch(n_);
            stream_<<finish(mode,iterations%2).dispatch(n_);
        }
        stream_<<lc::synchronize();
        // Validate the actual GPU responses against the same CPU operator.
        for(uint32_t mode=0;mode<3;++mode){
            std::vector<float4> d(n_),b(n_),next(n_),actual(n_);
            for(uint32_t i=0;i<n_;++i){
                d[i]=mode==2?t.emission[i]:t.rho[i]*(mode==0?t.injection[i].x:t.injection[i].y);
                b[i]=d[i];
            }
            for(uint32_t k=0;k<(mode==2?6u:5u);++k){
                for(uint32_t i=0;i<n_;++i){
                    auto sum=luisa::make_float4(0.f);
                    for(uint32_t j=t.row[i];j<t.row[i+1];++j)sum+=b[t.col[j]]*t.value[j];
                    next[i]=d[i]+t.rho[i]*sum;
                }
                b.swap(next);
            }
            stream_<<response_[mode].copy_to(actual.data())<<lc::synchronize();
            double e=0.,r=0.;
            for(uint32_t i=0;i<n_;++i)for(uint32_t c=0;c<3;++c){
                double ref=std::max(0.f,b[i][c]-d[i][c]),out=actual[i][c];
                if(!std::isfinite(out))throw std::runtime_error("GST nonfinite GPU response");
                e+=(out-ref)*(out-ref);r+=ref*ref;
            }
            double rel=std::sqrt(e/std::max(r,1.e-20));
            std::fprintf(stderr,"GST: GPU response %u relative L2 %.8g\n",mode,rel);
            if(rel>1.e-3&&e>1.e-12)throw std::runtime_error("GST GPU response validation failed");
        }
        // Fixed geometry and material reflectance: the three independent
        // responses are sufficient for every subsequent sun/sky RGB change.
        // Destroy construction-only shaders and buffers after synchronization.
        prepare=Shader1D<uint32_t>{};
        finish=Shader1D<uint32_t,uint32_t>{};
        for(auto &s:step)s=Shader1D<uint32_t>{};
        release(row_);release(col_);release(value_);release(rho_);release(emission_);
        for(auto &b:b_)release(b);
    }
    size_t device_bytes() const{return bytes_;}
    lc::UInt lookup(lc::Float3 p,lc::Float3 n,lc::UInt material) const {
        using namespace lc;
        Float4 origin=lo_;
        Float3 v=clamp((p-origin.xyz())*origin.w,lc::make_float3(0.f),lc::make_float3(float(cells_-1)));
        UInt x=cast<uint32_t>(v.x),y=cast<uint32_t>(v.y),z=cast<uint32_t>(v.z);
        Float3 a=abs(n);UInt face=4u;
        if_(n.z<0.f,[&]{face=5u;});
        if_((a.y>=a.x)&(a.y>=a.z),[&]{face=2u;if_(n.y<0.f,[&]{face=3u;});});
        if_((a.x>=a.y)&(a.x>=a.z),[&]{face=0u;if_(n.x<0.f,[&]{face=1u;});});
        UInt key=x|(y<<6u)|(z<<12u)|(face<<18u);
        UInt h=key^(material*0x9e3779b9u);h^=h>>16u;h*=0x7feb352du;
        h^=h>>15u;h*=0x846ca68bu;h^=h>>16u;
        UInt result=invalid;
        for(auto k:lc::dynamic_range(mask_+1u)){
            UInt4 e=table_->read((h+k)&mask_);
            if_(e.z==0u,[&]{break_();});
            if_((e.x==key)&(e.y==material),[&]{result=e.z-1u;break_();});
        }
        return result;
    }
    lc::Float3 material_rho(lc::UInt m) const{return source_rho_->read(lc::min(m,materials_-1u)).xyz();}
    lc::Float3 material_emission(lc::UInt m) const{return source_emission_->read(lc::min(m,materials_-1u)).xyz();}
    lc::Float3 indirect(lc::UInt patch,lc::Float3 sun,lc::Float3 sky) const {
        using namespace lc;
        Float3 r=lc::make_float3(0.f);
        if_(patch!=invalid,[&]{
            r=response_[0]->read(patch).xyz()*sun+response_[1]->read(patch).xyz()*sky+response_[2]->read(patch).xyz();
        });return r;
    }
    lc::Float3 direct(lc::Float3 p,lc::Float3 normal,lc::UInt material,lc::UInt patch,
                      lc::Float3 sun,lc::Float3 sky) const {
        using namespace lc;
        Float4 center=shadow_center_,u=shadow_u_,v=shadow_v_,d=shadow_d_,rect=shadow_rect_;
        Float3 q=p-center.xyz();
        Float x=(dot(q,u.xyz())-rect.x)*rect.z;
        Float y=(dot(q,v.xyz())-rect.y)*rect.w;
        Float depth=dot(q,d.xyz());
        Float cosine=dot(normal,d.xyz());
        Float vis=0.f;
        if_((x>=0.f)&(y>=0.f)&(x<float(shadow_size_))&(y<float(shadow_size_))&(cosine>1.e-4f),[&]{
            UInt ix=cast<uint32_t>(x),iy=cast<uint32_t>(y);
            UInt i=iy*shadow_size_+ix;
            // Compare receiver and occluder at the SAME shadow sample center.
            // This avoids much of the self-shadowing on sloped planar receivers.
            Float du=(x-cast<float>(ix)-.5f)/rect.z;
            Float dv=(y-cast<float>(iy)-.5f)/rect.w;
            Float receiver=depth+(dot(normal,u.xyz())*du+dot(normal,v.xyz())*dv)/cosine;
            if_(receiver+shadow_bias_>=shadow_->read(i),[&]{vis=1.f;});
        });
        Float3 irradiance=sun*(vis*max(0.f,cosine)*float(1./pi));
        if_(patch!=invalid,[&]{irradiance+=sky*injection_->read(patch).y;});
        return material_rho(material)*irradiance;
    }
};
} // namespace gst
