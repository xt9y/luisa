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
#include <cstring>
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
    uint32_t cells=48, footprint=160, shadow=2048, layers=48;
    uint32_t max_patches=262144, max_pairs=2000000;
    uint32_t angular_order=4;
    uint32_t visibility_budget_mib=128;
};
struct Stats {
    uint64_t triangles=0, samples=0, overflow_columns=0, dropped_pairs=0, dropped_patches=0;
    uint32_t directions=0, patches=0, coefficients=0, max_probe=1;
    uint64_t unmapped_sun_samples=0,coincident_layers=0;
    uint64_t visibility_triangles=0,visibility_bytes=0;
    bool visibility_available=false;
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
struct Patch {
    uint32_t key,material;
    double area=0.,sky=0.,sun=0.;
    V position_sum{},normal_sum{},anchor{},anchor_normal{};
};

// Static model visibility, separate from GST's exchange construction. A compact
// stackless BVH resolves receiver correspondence and deterministic visibility.
// No additional light paths are recursively traced. Memory is explicitly capped.
struct Visibility {
    std::vector<float4> vertices;
    std::vector<uint4> triangles; // source vertex indices, mesh domain
    std::vector<float4> nodes; // min.xyz, leaf start; max.xyz, count/escape.
    static V point(const float4 &p){return {p.x,p.y,p.z};}
    static V low(V a,V b){return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)};}
    static V high(V a,V b){return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)};}
    static double component(V p,int axis){return axis==0?p.x:axis==1?p.y:p.z;}
    V centroid(const uint4 &p)const{
        return (point(vertices[p.x])+point(vertices[p.y])+point(vertices[p.z]))*(1./3.);
    }
    void build_node(uint32_t first,uint32_t last,double pad){
        const uint32_t node=uint32_t(nodes.size()/2);
        nodes.emplace_back();nodes.emplace_back();
        V lo{1.e300,1.e300,1.e300},hi{-1.e300,-1.e300,-1.e300};
        V cl=lo,ch=hi;
        for(uint32_t i=first;i<last;++i){
            const auto &p=triangles[i];
            V a=point(vertices[p.x]),b=point(vertices[p.y]),c=point(vertices[p.z]);
            lo=low(lo,low(a,low(b,c)));hi=high(hi,high(a,high(b,c)));
            V center=(a+b+c)*(1./3.);cl=low(cl,center);ch=high(ch,center);
        }
        const uint32_t count=last-first;
        float code=0.f;
        float end=0.f;
        if(count<=16u){
            code=-float(first+1u);end=float(count);
        }else{
            V e=ch-cl;int axis=e.x>=e.y&&e.x>=e.z?0:e.y>=e.z?1:2;
            uint32_t mid=first+count/2u;
            std::nth_element(triangles.begin()+first,triangles.begin()+mid,
                triangles.begin()+last,[&](const uint4 &a,const uint4 &b){
                    return component(centroid(a),axis)<component(centroid(b),axis);
                });
            build_node(first,mid,pad);build_node(mid,last,pad);
            end=float(nodes.size()/2);
        }
        nodes[node*2u]=vec4(lo-V{pad,pad,pad},code);
        nodes[node*2u+1u]=vec4(hi+V{pad,pad,pad},end);
    }
    bool reserve(uint64_t vertex_count,uint64_t triangle_count,size_t budget){
        // Balanced leaves contain 8..16 triangles. A conservative upper bound
        // is 8 bytes of BVH nodes per triangle, plus 16-byte vertex/index records.
        const uint64_t node_words=(triangle_count/4u+2u)*2u;
        const uint64_t bytes=vertex_count*sizeof(float4)+triangle_count*sizeof(uint4)+node_words*sizeof(float4);
        if(!vertex_count||!triangle_count||vertex_count>UINT32_MAX||
           triangle_count>16777215u||bytes>budget)return false;
        vertices.reserve(size_t(vertex_count));
        triangles.reserve(size_t(triangle_count));
        nodes.reserve(size_t(node_words));
        return true;
    }
    bool finish(double cell){
        if(triangles.empty())return false;
        build_node(0u,uint32_t(triangles.size()),std::max(cell*2.e-6,1.e-8));
        return true;
    }
    size_t bytes()const{
        return vertices.size()*sizeof(float4)+triangles.size()*sizeof(uint4)+nodes.size()*sizeof(float4);
    }
};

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
    std::vector<float4> rho,emission,source_rho,source_emission,centroids,normals,anchors,anchor_normals;
    Visibility visibility;
    std::vector<float2> injection;
    std::vector<float> shadow_depth;
    Projection shadow_projection;

    const Material &material(uint32_t id) const {
        return materials[id<materials.size()-1?id:materials.size()-1];
    }
    uint32_t key(V p,uint32_t face,V normal) const {
        V grid=(p-lo)*(1./cell);
        auto q=[&](double v) {
            return uint32_t(std::clamp(std::floor(v),0.,double(cfg.cells-1)));
        };
        uint32_t x=q(grid.x),y=q(grid.y),z=q(grid.z);
        V center{double(x)+.5,double(y)+.5,double(z)+.5};
        // Oriented plane offset at the cell center. Dividing by the signed
        // dominant component makes the two sides share the plane bin, without
        // combining nearby parallel walls into one radiance unknown.
        double component=face<2u?normal.x:face<4u?normal.y:normal.z;
        double plane=dot(normal,grid-center)/component;
        uint32_t bin=uint32_t(std::clamp(std::floor((plane+1.5)*(8./3.)),0.,7.));
        return x|(y<<6u)|(z<<12u)|(face<<18u)|(bin<<21u);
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
                hit(uint32_t(y)*p.size+uint32_t(x),float(z),key(world,f,n),t.material,facing>0.,n,world);
            }
        });
    }
    template<class Visit,class BuildVisibility>
    static Transport build(V low,V high,std::vector<Material> mats,const Visit &visit,
                           const BuildVisibility &build_visibility,Config config={}) {
        Transport t;t.cfg=config;t.lo=low;t.hi=high;t.center=(low+high)*.5;
        if(!finite(low)||!finite(high)||high.x<low.x||high.y<low.y||high.z<low.z)
            throw std::runtime_error("GST invalid scene bounds");
        if(config.cells<2||config.cells>64||config.footprint<8||config.footprint>256||
           config.shadow<8||config.shadow>4096||config.layers<2||config.layers>64||
           config.max_patches<1||config.max_patches>262144||config.max_pairs<1||
           config.max_pairs>2000000||(config.angular_order<2||config.angular_order>4))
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
        struct Hit {float z,nx,ny,nz;uint32_t key,material;bool front;};
        size_t pixels=size_t(config.footprint)*config.footprint;
        std::vector<Hit> hits(pixels*config.layers);
        std::vector<uint8_t> counts(pixels),overflow(pixels);
        const double q=1./std::sqrt(3.);
        const std::vector<std::pair<double,double>> quadrature=config.angular_order==4
            ?std::vector<std::pair<double,double>>{
                {-.8611363115940526,.3478548451374538},{-.3399810435848563,.6521451548625461},
                { .3399810435848563,.6521451548625461},{ .8611363115940526,.3478548451374538}}
            :config.angular_order==3
                ?std::vector<std::pair<double,double>>{{-std::sqrt(3./5.),5./9.},{0.,8./9.},{std::sqrt(3./5.),5./9.}}
                :std::vector<std::pair<double,double>>{{-q,1.},{q,1.}};
        const uint32_t direction_count=3u*config.angular_order*config.angular_order;
        // Integrate an unoriented family of lines. Each opaque sheet has two
        // distinct sides; no energy passes through it. This matches Nanite's
        // two-sided rasterization even for reversed or inconsistent winding.
        for(int chart=0;chart<3;++chart)for(auto [a,wa]:quadrature)for(auto [b,wb]:quadrature){
            V d=chart==0?V{1,a,b}:chart==1?V{a,1,b}:V{a,b,1};
            auto p=t.projection(d,config.footprint);
            const double w=wa*wb*p.dx*p.dy/(pi*std::pow(1.+a*a+b*b,1.5));
            std::fill(counts.begin(),counts.end(),0);std::fill(overflow.begin(),overflow.end(),0);
            t.raster(p,visit,[&](uint32_t px,float z,uint32_t key,uint32_t m,bool f,V normal,V){
                if(overflow[px])return;
                auto &n=counts[px];
                if(n==config.layers){overflow[px]=1;return;}
                hits[size_t(px)*config.layers+n++]={z,float(normal.x),float(normal.y),float(normal.z),key,m,f};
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
                       (h[j].key&~(7u<<18u))==(h[k-1].key&~(7u<<18u))&&
                       h[j].material==h[k-1].material&&
                       std::abs(double(h[j].nx)*h[k-1].nx+double(h[j].ny)*h[k-1].ny+
                                double(h[j].nz)*h[k-1].nz)>.99999)continue;
                    h[k++]=h[j];
                }
                n=k;
                // Merge equal-depth intersections into physical layers.
                // Multiple source meshes can describe the same coplanar
                // surface. Giving every hit full mass but only the first/last
                // hit exchange produces arbitrary black radiance coefficients.
                // Share the footprint measure among unique supports in each
                // layer. Pair weights are reciprocal, and the total transfer
                // through each free-space gap is exactly w.
                struct Layer {
                    uint32_t first{},last{};
                    std::array<uint32_t,64> positive{},negative{};
                    uint32_t np{},nn{};
                };
                // Store only two adjacent layers, never a 64x64 stack arena.
                Layer previous{},current{};
                const double x=p.x0+(double(px%p.size)+.5)*p.dx;
                const double y=p.y0+(double(px/p.size)+.5)*p.dy;
                for(uint32_t first=0;first<n;){
                    uint32_t last=first+1;
                    const double tolerance=std::max(t.cell*1.e-6,std::abs(double(h[first].z))*4.e-7);
                    while(last<n&&double(h[last].z)-h[first].z<=tolerance)++last;
                    if(last-first>1)++t.stats.coincident_layers;
                    current.first=first;current.last=last;
                    current.np=current.nn=0;
                    std::array<V,64> pos_world{},neg_world{},pos_normal{},neg_normal{};
                    auto unique=[&](auto &list,uint32_t &count,auto &points,auto &normals,
                                    uint32_t id,V world,V normal){
                        // Invalid (budget-limited) supports still retain their
                        // share of the measure, but never create light paths.
                        if(id!=invalid){
                            for(uint32_t i=0;i<count;++i)if(list[i]==id)return;
                        }
                        list[count]=id;points[count]=world;normals[count]=normal;++count;
                    };
                    for(uint32_t j=first;j<last;++j){
                        V world=p.center+p.u*x+p.v*y+p.d*double(h[j].z);
                        V normal{h[j].nx,h[j].ny,h[j].nz};
                        if(!h[j].front)normal=normal*(-1.);
                        const uint32_t key=h[j].front?h[j].key:(h[j].key^(1u<<18u));
                        unique(current.positive,current.np,pos_world,pos_normal,
                            get_patch(key,h[j].material),world,normal);
                        unique(current.negative,current.nn,neg_world,neg_normal,
                            get_patch(key^(1u<<18u),h[j].material),world,normal*(-1.));
                        ++t.stats.samples;
                    }
                    auto mass=[&](const auto &list,uint32_t count,const auto &points,const auto &normals){
                        const double share=w/double(count);
                        for(uint32_t j=0;j<count;++j){
                            if(list[j]==invalid)continue;
                            auto &patch=t.patches[list[j]];
                            if(patch.area==0.){
                                patch.anchor=points[j]-t.lo;
                                patch.anchor_normal=normals[j];
                            }
                            patch.area+=share;
                            patch.position_sum=patch.position_sum+(points[j]-t.lo)*share;
                            patch.normal_sum=patch.normal_sum+normals[j]*share;
                        }
                    };
                    mass(current.positive,current.np,pos_world,pos_normal);
                    mass(current.negative,current.nn,neg_world,neg_normal);
                    if(first==0){
                        for(uint32_t j=0;j<current.nn;++j)
                            if(current.negative[j]!=invalid)
                                t.patches[current.negative[j]].sky+=w/double(current.nn);
                    }else{
                        const double share=w/(double(previous.np)*double(current.nn));
                        for(uint32_t i=0;i<previous.np;++i)
                            for(uint32_t j=0;j<current.nn;++j)
                                exchange(previous.positive[i],current.negative[j],share);
                    }
                    if(last==n){
                        for(uint32_t j=0;j<current.np;++j)
                            if(current.positive[j]!=invalid)
                                t.patches[current.positive[j]].sky+=w/double(current.np);
                    }
                    previous=current;first=last;
                }
            }
            ++t.stats.directions;
            std::fprintf(stderr,"GST: projected direction %u/%u, %zu patches\n",t.stats.directions,direction_count,t.patches.size());
        }
        // The large per-direction scratch is no longer needed during shadow
        // construction. Do not retain both peak allocations.
        std::vector<Hit>().swap(hits);
        std::vector<uint8_t>().swap(counts);
        std::vector<uint8_t>().swap(overflow);
        // One independent light-direction depth sweep provides direct shadows.
        // The same nearest-surface samples inject the sunlight into GST.
        t.shadow_projection=t.projection(sun_direction(),config.shadow);
        auto &sp=t.shadow_projection;
        const size_t sn=size_t(sp.size)*sp.size;
        t.shadow_depth.assign(sn,-std::numeric_limits<float>::max());
        // High-resolution shadow visibility and transport injection are
        // independent. The former needs a single depth value; the latter
        // must distribute sunlight to all coincident visible supports.
        t.raster(sp,visit,[&](uint32_t px,float z,uint32_t,uint32_t,bool,V,V){
            t.shadow_depth[px]=std::max(t.shadow_depth[px],z);
        });
        auto injection_projection=t.projection(sun_direction(),std::min(512u,config.footprint*3u));
        const auto &ip=injection_projection;
        const size_t in=size_t(ip.size)*ip.size;
        std::vector<float> sun_depth(in,-std::numeric_limits<float>::max());
        std::vector<uint32_t> sun_count(in,0u);
        auto tied=[&](float z,float top){
            return std::abs(double(z)-top)<=std::max(t.cell*1.e-6,std::abs(double(top))*4.e-7);
        };
        t.raster(ip,visit,[&](uint32_t px,float z,uint32_t,uint32_t,bool,V,V){
            if(z>sun_depth[px])sun_depth[px]=z;
        });
        t.raster(ip,visit,[&](uint32_t px,float z,uint32_t,uint32_t,bool,V,V){
            if(tied(z,sun_depth[px]))++sun_count[px];
        });
        t.raster(ip,visit,[&](uint32_t px,float z,uint32_t key,uint32_t m,bool f,V,V){
            if(!sun_count[px]||!tied(z,sun_depth[px]))return;
            auto it=ids.find((uint64_t(m)<<32)|(f?key:key^(1u<<18u)));
            if(it!=ids.end())
                t.patches[it->second].sun+=ip.dx*ip.dy/(pi*double(sun_count[px]));
            else ++t.stats.unmapped_sun_samples;
        });
        std::vector<float>().swap(sun_depth);
        std::vector<uint32_t>().swap(sun_count);
        if(t.patches.empty()){
            // A geometry/coverage failure must not masquerade as working GI.
            throw std::runtime_error("GST: no resolved surface footprints in imported scene");
        }
        const uint32_t n=uint32_t(t.patches.size());
        t.row.assign(size_t(n)+1,0);
        std::vector<std::pair<uint64_t,double>> sorted(edges.begin(),edges.end());
        std::unordered_map<uint64_t,double>().swap(edges);
        std::unordered_map<uint64_t,uint32_t>().swap(ids);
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
            t.centroids.push_back(vec4(p.position_sum*(1./std::max(p.area,1.e-30))));
            t.normals.push_back(vec4(unit(p.normal_sum)));
            t.anchors.push_back(vec4(p.anchor));t.anchor_normals.push_back(vec4(p.anchor_normal));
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
            uint32_t probes=1;
            while(t.table[j].z){j=(j+1)&(size-1);++probes;}
            t.stats.max_probe=std::max(t.stats.max_probe,probes+1u);
            t.table[j]=make_uint4(p.key,p.material,i+1,0u);
        }
        t.stats.patches=n;t.stats.coefficients=t.row.back();
        // Keep the visibility accelerator within a separately reported budget.
        // If a scene exceeds it, the old projected visibility remains explicit;
        // never advertise exact visibility when the original model is absent.
        std::vector<std::pair<uint64_t,double>>().swap(sorted);
        t.stats.visibility_available=build_visibility(t.visibility,t.lo,t.cell,
            size_t(config.visibility_budget_mib)*1048576u);
        t.stats.visibility_triangles=t.visibility.triangles.size();
        t.stats.visibility_bytes=t.visibility.bytes();
        std::fprintf(stderr,"GST: model visibility %s, %llu triangles, %.2f MiB\n",
            t.stats.visibility_available?"enabled":"UNAVAILABLE (budget or empty geometry)",
            (unsigned long long)t.stats.visibility_triangles,
            double(t.stats.visibility_bytes)/1048576.);
        std::fprintf(stderr,"GST: %llu source triangles, %u patches, %u exchange coefficients, row max %.6f; overflow columns %llu, dropped pairs %llu, dropped patches %llu\n",
            (unsigned long long)t.stats.triangles,n,t.stats.coefficients,t.stats.max_row,
            (unsigned long long)t.stats.overflow_columns,(unsigned long long)t.stats.dropped_pairs,
            (unsigned long long)t.stats.dropped_patches);
        return t;
    }
};

class Gpu {
    lc::Device &gpu_;lc::Stream &stream_;
    uint32_t n_,mask_,cells_,materials_,shadow_size_,max_probe_;
    float4 lo_,shadow_center_,shadow_u_,shadow_v_,shadow_d_,shadow_rect_;
    float shadow_bias_,epsilon_,trace_distance_;
    uint32_t node_count_=0;
    bool exact_visibility_=false;
    size_t bytes_=0;
    lc::Buffer<uint4> table_;
    lc::Buffer<uint32_t> row_,col_;
    lc::Buffer<float> value_,shadow_;
    lc::Buffer<float4> visibility_nodes_,visibility_vertices_,anchors_,anchor_normals_;
    lc::Buffer<uint4> visibility_triangles_;
    lc::Buffer<float2> injection_;
    lc::Buffer<float4> rho_,emission_,source_rho_,source_emission_,centroids_,normals_,b_[2],response_[3];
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
         cells_(t.cfg.cells),materials_(uint32_t(t.source_rho.size())),shadow_size_(t.cfg.shadow),max_probe_(t.stats.max_probe),
         lo_(vec4(t.lo,float(1./t.cell))),
         shadow_center_(vec4(t.shadow_projection.center)),shadow_u_(vec4(t.shadow_projection.u)),
         shadow_v_(vec4(t.shadow_projection.v)),shadow_d_(vec4(t.shadow_projection.d)),
         shadow_rect_(make_float4(float(t.shadow_projection.x0),float(t.shadow_projection.y0),
            float(1./t.shadow_projection.dx),float(1./t.shadow_projection.dy))),
         shadow_bias_(float(std::max(t.shadow_projection.dx,t.shadow_projection.dy)*.12)),
         epsilon_(float(std::max(t.cell*1.e-5,1.e-7))),
         trace_distance_(float(std::sqrt(dot(t.hi-t.lo,t.hi-t.lo))+t.cell*2.)),
         node_count_(uint32_t(t.visibility.nodes.size()/2)),
         exact_visibility_(t.stats.visibility_available),stats(t.stats) {
        using namespace lc;
        table_=upload(t.table);row_=upload(t.row);col_=upload(t.col);value_=upload(t.value);
        injection_=upload(t.injection);rho_=upload(t.rho);emission_=upload(t.emission);
        source_rho_=upload(t.source_rho);source_emission_=upload(t.source_emission);shadow_=upload(t.shadow_depth);
        centroids_=upload(t.centroids);normals_=upload(t.normals);
        anchors_=upload(t.anchors);anchor_normals_=upload(t.anchor_normals);
        if(exact_visibility_){
            visibility_nodes_=upload(t.visibility.nodes);
            visibility_vertices_=upload(t.visibility.vertices);
            visibility_triangles_=upload(t.visibility.triangles);
        }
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
    bool exact_visibility()const{return exact_visibility_;}
    struct VisibilityHit { lc::Float t;lc::Float3 normal;lc::UInt material;lc::Bool hit; };
    // Trace an exact triangle visibility segment through the original model.
    // The returned normal faces the ray origin. All arithmetic is scene-local.
    VisibilityHit trace(lc::Float3 origin,lc::Float3 direction,lc::Float limit,
                        lc::UInt domain,lc::Float3 normal_filter,bool filter,bool any_hit=false) const {
        using namespace lc;
        Float nearest=limit;
        Float3 hit_normal=lc::make_float3(0.f);
        UInt hit_material=invalid;
        Bool found=false;
        if(exact_visibility_){
            Float3 safe=direction;
            for(uint32_t a=0;a<3;++a){
                if_(abs(safe[a])<1.e-12f,[&]{
                    Float sign=1.f;if_(safe[a]<0.f,[&]{sign=-1.f;});
                    safe[a]=sign*1.e-12f;
                });
            }
            Float3 inv=1.f/safe;
            UInt index=0u;
            for(auto iteration:lc::dynamic_range(node_count_)){
                if_(index>=node_count_,[&]{break_();});
                if(any_hit)if_(found,[&]{break_();});
                Float4 low=visibility_nodes_->read(index*2u);
                Float4 high=visibility_nodes_->read(index*2u+1u);
                Float3 l=(low.xyz()-origin)*inv,h=(high.xyz()-origin)*inv;
                Float3 mn=min(l,h),mx=max(l,h);
                Float near=max(max(mn.x,mn.y),max(mn.z,epsilon_*.1f));
                Float far=min(min(mx.x,mx.y),min(mx.z,nearest));
                if_(near<=far,[&]{
                    if_(low.w<0.f,[&]{
                        UInt first=cast<uint32_t>(-low.w)-1u;
                        UInt count=cast<uint32_t>(high.w);
                        for(auto k:lc::dynamic_range(count)){
                            UInt4 triangle=visibility_triangles_->read(first+k);
                            UInt material=triangle.w;
                            Bool accepted=true;
                            if(filter)accepted=material==domain;
                            if_(accepted,[&]{
                                Float3 a=visibility_vertices_->read(triangle.x).xyz();
                                Float3 b=visibility_vertices_->read(triangle.y).xyz();
                                Float3 c=visibility_vertices_->read(triangle.z).xyz();
                                Float3 e1=b-a,e2=c-a;
                                Float3 normal=cross(e1,e2);
                                Float n2=dot(normal,normal);
                                Float3 h=cross(direction,e2);
                                Float determinant=dot(e1,h);
                                if_((abs(determinant)>1.e-20f)&(n2>1.e-30f),[&]{
                                    normal/=sqrt(n2);
                                    Bool facing=true;
                                    if(filter)facing=abs(dot(normal,normal_filter))>.65f;
                                    if_(facing,[&]{
                                        Float inverse=1.f/determinant;
                                        Float3 delta=origin-a;
                                        Float u=dot(delta,h)*inverse;
                                        Float3 q=cross(delta,e1);
                                        Float v=dot(direction,q)*inverse;
                                        Float distance=dot(e2,q)*inverse;
                                        if_((u>=-1.e-6f)&(v>=-1.e-6f)&(u+v<=1.000001f)&
                                            (distance>epsilon_*.1f)&(distance<nearest),[&]{
                                            nearest=distance;found=true;hit_material=material;
                                            if_(dot(normal,direction)>0.f,[&]{normal=-normal;});
                                            hit_normal=normal;
                                        });
                                    });
                                });
                            });
                        }
                    });
                    index+=1u;
                }).else_([&]{
                    if_(low.w<0.f,[&]{index+=1u;})
                    .else_([&]{index=cast<uint32_t>(high.w);});
                });
            }
        }
        return {nearest,hit_normal,hit_material,found};
    }
    struct Receiver { lc::Float3 position,normal;lc::Bool mapped; };
    Receiver receiver(lc::Float3 p,lc::Float3 n,lc::UInt domain) const {
        using namespace lc;
        Float3 position=p,normal=n;
        Bool mapped=false;
        if(exact_visibility_){
            Float4 origin=lo_;
            Float3 local=p-origin.xyz();
            Float reach=.3f/origin.w;
            Float offset=epsilon_*2.f;
            // Search both sides for the closest compatible original surface,
            // not an arbitrary neighboring cell or other material.
            auto a=trace(local+n*offset,-n,reach+offset,domain,n,true);
            auto b=trace(local-n*offset,n,reach+offset,domain,n,true);
            Float best=reach;
            if_(a.hit,[&]{
                best=abs(a.t-offset);
                position=p+n*(offset-a.t);normal=a.normal;mapped=true;
            });
            if_(b.hit&(abs(b.t-offset)<best),[&]{
                position=p+n*(b.t-offset);normal=b.normal;mapped=true;
            });
            if_(dot(normal,n)<0.f,[&]{normal=-normal;});
        }
        return {position,normal,mapped};
    }
    lc::Bool support_visible(lc::Float3 local,lc::Float3 normal,lc::UInt patch)const{
        using namespace lc;
        Bool visible=true;
        if(exact_visibility_){
            Float3 pn=anchor_normals_->read(patch).xyz();
            Float3 a=local+normal*(epsilon_*3.f);
            Float3 b=anchors_->read(patch).xyz()+pn*(epsilon_*3.f);
            Float3 d=b-a;Float distance=sqrt(dot(d,d));
            if_(distance>epsilon_*8.f,[&]{
                auto hit=trace(a,d/distance,distance-epsilon_*3.f,0u,
                    lc::make_float3(0.f),false,true);
                visible=!hit.hit;
            });
        }
        return visible;
    }
    lc::UInt lookup_key(lc::UInt key,lc::UInt material) const {
        using namespace lc;
        UInt h=key^(material*0x9e3779b9u);h^=h>>16u;h*=0x7feb352du;
        h^=h>>15u;h*=0x846ca68bu;h^=h>>16u;
        UInt result=invalid;
        for(auto k:lc::dynamic_range(max_probe_)){
            UInt4 e=table_->read((h+k)&mask_);
            if_(e.z==0u,[&]{break_();});
            if_((e.x==key)&(e.y==material),[&]{result=e.z-1u;break_();});
        }
        return result;
    }
    lc::UInt surface_key(lc::UInt3 c,lc::UInt face,lc::Float3 grid,
                         lc::Float3 n,lc::Float component,lc::Int offset) const {
        using namespace lc;
        Float3 center=lc::make_float3(cast<float>(c.x)+.5f,
            cast<float>(c.y)+.5f,cast<float>(c.z)+.5f);
        Float plane=dot(n,grid-center)/component;
        Int bin=cast<int>(clamp(floor((plane+1.5f)*(8.f/3.f)),0.f,7.f));
        Int candidate=bin+offset;
        UInt key=invalid;
        if_((candidate>=0)&(candidate<=7),[&]{
            key=c.x|(c.y<<6u)|(c.z<<12u)|(face<<18u)|(cast<uint32_t>(candidate)<<21u);
        });
        return key;
    }
    struct Sample {
        lc::Float3 indirect;
        lc::Float sky,weight,unresolved;
        lc::Bool gathered,sky_uncertain;
    };
    lc::Float3 radiance(lc::UInt patch,lc::UInt material,lc::Float3 sun,lc::Float3 sky,
                        bool outgoing) const {
        using namespace lc;
        Float3 r=response_[0]->read(patch).xyz()*sun+
            response_[1]->read(patch).xyz()*sky+response_[2]->read(patch).xyz();
        if(outgoing){
            Float2 f=injection_->read(patch);
            r+=material_rho(material)*(sun*f.x+sky*f.y)+material_emission(material);
        }
        return r;
    }
    Sample sample_field(lc::Float3 p,lc::Float3 n,lc::UInt material,
                  lc::Float3 sun,lc::Float3 sky,bool read_bounce,bool read_sky,
                  bool outgoing=false,bool check_visibility=true) const {
        using namespace lc;
        Float4 origin=lo_;
        Float3 local=p-origin.xyz();
        Float3 grid=clamp(local*origin.w-.5f,lc::make_float3(0.f),lc::make_float3(float(cells_-1)));
        Float3 lower=floor(grid),f=grid-lower;
        UInt3 cell0=lc::make_uint3(cast<uint32_t>(lower.x),cast<uint32_t>(lower.y),cast<uint32_t>(lower.z));
        Float3 result=lc::make_float3(0.f);Float env=0.f,total=0.f;
        Float sky_min=1.f,sky_max=0.f;
        Bool uncertain=false;
        Float3 absn=abs(n);
        // Reconstruct from adjacent surface supports rather than sampling a
        // nearest P0 voxel. Reject different meshes, opposite normals and
        // separated planes; interpolation is in world space, not screen space.
        for(auto j:lc::dynamic_range(8u)){
            UInt bx=j&1u,by=(j>>1u)&1u,bz=(j>>2u)&1u;
            UInt3 c=min(cell0+lc::make_uint3(bx,by,bz),lc::make_uint3(cells_-1));
            Float wx=1.f-f.x,wy=1.f-f.y,wz=1.f-f.z;
            if_(bx!=0u,[&]{wx=f.x;});if_(by!=0u,[&]{wy=f.y;});if_(bz!=0u,[&]{wz=f.z;});
            Float spatial=wx*wy*wz;
            if_(spatial>1.e-6f,[&]{
                for(auto axis_id:lc::dynamic_range(3u)){
                    Float component=n[axis_id],strength=absn[axis_id];
                    if_(strength>.35f,[&]{
                        UInt face=axis_id*2u;
                        if_(component<0.f,[&]{face+=1u;});
                        for(auto bi:lc::dynamic_range(3u)){
                        UInt key=surface_key(c,face,local*origin.w,n,component,cast<int>(bi)-1);
                        UInt patch=invalid;
                        if_(key!=invalid,[&]{patch=lookup_key(key,material);});
                        if_(patch!=invalid,[&]{
                            Float3 pn=normals_->read(patch).xyz();
                            Float3 delta=local-centroids_->read(patch).xyz();
                            Float nd=dot(n,pn);
                            Float plane=abs(dot(delta,pn))*origin.w;
                            Float weight=spatial*max(strength-.35f,0.f)
                                *clamp((nd-.65f)/.35f,0.f,1.f)
                                *clamp(1.f-plane/.18f,0.f,1.f);
                            if_(weight>1.e-8f,[&]{
                                Bool visible=true;
                                if(check_visibility)visible=support_visible(local,n,patch);
                                if_(visible,[&]{
                                    if(read_bounce)result+=radiance(patch,material,sun,sky,outgoing)*weight;
                                    if(read_sky){
                                        Float visibility=injection_->read(patch).y;
                                        env+=visibility*weight;
                                        sky_min=min(sky_min,visibility);
                                        sky_max=max(sky_max,visibility);
                                    }
                                    total+=weight;
                                });
                            });
                        });
                        }
                    });
                }
            });
        }
        // A very thin or curved source surface can miss the eight primary
        // footprint supports. Try nearby supports ONLY in the same source
        // mesh, with a compatible oriented plane, rather than invent ambient
        // light or copy coefficients across unrelated geometry.
        if_(total<=1.e-8f,[&]{
            Float best=1.e30f;UInt nearest=invalid;
            Float3 base_cell=floor(clamp(local*origin.w,lc::make_float3(0.f),
                lc::make_float3(float(cells_-1))));
            for(auto j:lc::dynamic_range(27u)){
                Float3 offset=lc::make_float3(cast<float>(j%3u)-1.f,
                    cast<float>((j/3u)%3u)-1.f,cast<float>(j/9u)-1.f);
                Float3 q=clamp(base_cell+offset,lc::make_float3(0.f),lc::make_float3(float(cells_-1)));
                UInt3 c=lc::make_uint3(cast<uint32_t>(q.x),cast<uint32_t>(q.y),cast<uint32_t>(q.z));
                for(auto axis_id:lc::dynamic_range(3u)){
                    Float component=n[axis_id];
                    if_(abs(component)>.35f,[&]{
                        UInt face=axis_id*2u;
                        if_(component<0.f,[&]{face+=1u;});
                        for(auto bi:lc::dynamic_range(3u)){
                        UInt key=surface_key(c,face,local*origin.w,n,component,cast<int>(bi)-1);
                        UInt patch=invalid;
                        if_(key!=invalid,[&]{patch=lookup_key(key,material);});
                        if_(patch!=invalid,[&]{
                            Float3 pn=normals_->read(patch).xyz();
                            Float3 delta=(local-centroids_->read(patch).xyz())*origin.w;
                            Float plane=abs(dot(delta,pn)),nd=dot(n,pn);
                            Float distance=dot(delta,delta);
                            Float score=distance+4.f*plane*plane+2.f*(1.f-nd);
                            if_((nd>.65f)&(plane<.18f)&(distance<2.25f)&(score<best),[&]{
                                Bool visible=true;
                                if(check_visibility)visible=support_visible(local,n,patch);
                                if_(visible,[&]{best=score;nearest=patch;});
                            });
                        });
                        }
                    });
                }
            }
            if_(nearest!=invalid,[&]{
                if(read_bounce)result=radiance(nearest,material,sun,sky,outgoing);
                if(read_sky){env=injection_->read(nearest).y;uncertain=true;}
                total=1.f;
            });
        }).else_([&]{
            result/=total;env/=total;
            if(read_sky)uncertain=(sky_min<.025f)&(sky_max>.05f);
        });
        return {result,env,total,lc::Float(0.f),lc::Bool(false),uncertain};
    }

    // Deterministic final gathering of the already-solved GST field. A ray is
    // only a geometric visibility query, never a stochastic bounce solver.
    // Missing source radiance is counted as unresolved, not as open sky.
    Sample gather(lc::Float3 p,lc::Float3 n,lc::UInt material,
                  lc::Float3 sun,lc::Float3 sky,bool read_bounce,bool read_sky) const {
        using namespace lc;
        Float3 result=lc::make_float3(0.f);
        Float env=0.f,total=0.f,missing=0.f;
        if(exact_visibility_){
            Float4 origin=lo_;
            Float3 local=p-origin.xyz();
            // The same cubed-hemisphere quadrature family as construction.
            // Use 3x3 Gauss samples on each positive chart, orient to receiver.
            for(auto j:lc::dynamic_range(27u)){
                UInt chart=j/9u,ia=(j/3u)%3u,ib=j%3u;
                Float a=(cast<float>(ia)-1.f)*.7745966692f;
                Float b=(cast<float>(ib)-1.f)*.7745966692f;
                Float wa=5.f/9.f,wb=5.f/9.f;
                if_(ia==1u,[&]{wa=8.f/9.f;});if_(ib==1u,[&]{wb=8.f/9.f;});
                Float3 d=lc::make_float3(1.f,a,b);
                if_(chart==1u,[&]{d=lc::make_float3(a,1.f,b);});
                if_(chart==2u,[&]{d=lc::make_float3(a,b,1.f);});
                Float length2=dot(d,d);
                d/=sqrt(length2);
                Float cosine=dot(d,n);
                if_(cosine<0.f,[&]{d=-d;cosine=-cosine;});
                Float w=wa*wb*cosine/(float(pi)*length2*sqrt(length2));
                if_(w>1.e-7f,[&]{
                    total+=w;
                    auto hit=trace(local+n*(epsilon_*3.f),d,trace_distance_,
                        0u,lc::make_float3(0.f),false);
                    if_(hit.hit,[&]{
                        if(read_bounce){
                            Float3 point=p+n*(epsilon_*3.f)+d*hit.t;
                            auto source=sample_field(point,hit.normal,hit.material,sun,sky,
                                true,false,true,true);
                            if_(source.weight>1.e-8f,[&]{
                                result+=source.indirect*w;
                            }).else_([&]{missing+=w;});
                        }
                    }).else_([&]{
                        if(read_sky)env+=w;
                    });
                });
            }
            if_(total>1.e-8f,[&]{
                result=material_rho(material)*result/total;
                env/=total;missing/=total;
            });
        }
        return {result,env,total,missing,lc::Bool(true),lc::Bool(false)};
    }
    Sample sample(lc::Float3 p,lc::Float3 n,lc::UInt material,
                  lc::Float3 sun,lc::Float3 sky,bool read_bounce,bool read_sky) const {
        using namespace lc;
        auto out=sample_field(p,n,material,sun,sky,read_bounce,read_sky);
        if(exact_visibility_){
            if_(out.weight<=1.e-8f,[&]{
                auto g=gather(p,n,material,sun,sky,read_bounce,read_sky);
                out.indirect=g.indirect;out.sky=g.sky;out.unresolved=g.unresolved;
                out.gathered=true;out.sky_uncertain=false;
                // Full failure remains missing. Partial coverage is separately
                // visible in diagnostics, not silently reported as a pass.
                if_(g.unresolved<.999f,[&]{out.weight=g.weight;});
            });
            // A mixture of fully occluded and exposed supports can leak sky
            // across a visibility boundary even with geometric interpolation.
            // Re-evaluate only those uncertain receivers with model visibility.
            if(read_sky)if_(out.sky_uncertain&(!out.gathered),[&]{
                auto sky_only=gather(p,n,material,sun,sky,false,true);
                out.sky=sky_only.sky;out.sky_uncertain=false;
            });
        }
        return out;
    }
    lc::Float sky_visibility(lc::Float3 p,lc::Float3 n,lc::UInt domain) const {
        using namespace lc;
        return gather(p,n,domain,lc::make_float3(0.f),lc::make_float3(0.f),false,true).sky;
    }
    lc::Float3 material_rho(lc::UInt m) const{return source_rho_->read(lc::min(m,materials_-1u)).xyz();}
    lc::Float3 material_emission(lc::UInt m) const{return source_emission_->read(lc::min(m,materials_-1u)).xyz();}
    lc::Float shadow_visibility(lc::Float3 p,lc::Float3 normal) const {
        using namespace lc;
        Float4 center=shadow_center_,u=shadow_u_,v=shadow_v_,d=shadow_d_,rect=shadow_rect_;
        if(exact_visibility_){
            Float vis=0.f;
            if_(dot(normal,d.xyz())>1.e-4f,[&]{
                Float4 origin=lo_;
                auto h=trace(p-origin.xyz()+normal*(epsilon_*3.f),d.xyz(),
                    trace_distance_,0u,lc::make_float3(0.f),false,true);
                if_(!h.hit,[&]{vis=1.f;});
            });
            return vis;
        }
        Float3 q=p-center.xyz();
        Float x=(dot(q,u.xyz())-rect.x)*rect.z;
        Float y=(dot(q,v.xyz())-rect.y)*rect.w;
        Float depth=dot(q,d.xyz());
        Float cosine=dot(normal,d.xyz());
        Float vis=0.f;
        if_((x>=0.f)&(y>=0.f)&(x<float(shadow_size_))&(y<float(shadow_size_))&(cosine>1.e-4f),[&]{
            // Bilinear reconstruction of four independent, receiver-plane
            // corrected visibility samples. No large blur kernel or history.
            Float fx=x-.5f,fy=y-.5f;
            Float lx=floor(fx),ly=floor(fy);
            Float tx=fx-lx,ty=fy-ly;
            for(auto j:lc::dynamic_range(4u)){
                UInt bx=j&1u,by=(j>>1u)&1u;
                Float xx=lx+cast<float>(bx),yy=ly+cast<float>(by);
                UInt ix=cast<uint32_t>(clamp(xx,0.f,float(shadow_size_-1)));
                UInt iy=cast<uint32_t>(clamp(yy,0.f,float(shadow_size_-1)));
                Float du=(x-cast<float>(ix)-.5f)/rect.z;
                Float dv=(y-cast<float>(iy)-.5f)/rect.w;
                Float receiver=depth+(dot(normal,u.xyz())*du+dot(normal,v.xyz())*dv)/cosine;
                Float wx=1.f-tx,wy=1.f-ty;
                if_(bx!=0u,[&]{wx=tx;});if_(by!=0u,[&]{wy=ty;});
                if_(receiver+shadow_bias_>=shadow_->read(iy*shadow_size_+ix),[&]{vis+=wx*wy;});
            }
        });
        return vis;
    }
    lc::Float3 direct(lc::Float3 p,lc::Float3 geometric_normal,lc::Float3 shading_normal,
                      lc::UInt material,lc::Float sky_factor,lc::Float3 sun,lc::Float3 sky) const {
        using namespace lc;
        Float4 d=shadow_d_;
        Float vis=shadow_visibility(p,geometric_normal);
        Float3 irradiance=sun*(vis*max(0.f,dot(shading_normal,d.xyz()))*float(1./pi));
        return material_rho(material)*(irradiance+sky*sky_factor);
    }
};
} // namespace gst
