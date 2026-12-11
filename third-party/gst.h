#pragma once
// GST: bounded, deterministic projected-footprint diffuse transport.
// Original model geometry, deterministic visibility queries and static surface
// responses. No external transport files or temporal radiance history.
// Chart-local continuous P1 mass-lumped surface basis; projected exchange
// plus deterministic geometric refinement. Not a full exact Galerkin solver.
#include <luisa/luisa-compute.h>
#include <luisa/dsl/syntax.h>
#include <algorithm>
#include <bit>
#include <thread>
#include <atomic>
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
namespace lcompute = luisa::compute;
using luisa::float4;
using luisa::float2;
using luisa::uint4;
using luisa::make_float4;
using luisa::make_float2;
using luisa::make_uint4;
constexpr uint32_t invalid = UINT32_MAX;
constexpr uint32_t beam_branch=UINT32_MAX-1u;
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
    V low{1.e300,1.e300,1.e300},high{-1.e300,-1.e300,-1.e300},normal{};
    float4 grid{},orientation{};
    double area=0.;
};
struct Triangle { V a,b,c; uint32_t material=invalid; };
struct Config {
    uint32_t cells=56, footprint=224, shadow=1024, layers=64;
    uint32_t max_patches=1048576, max_pairs=6000000;
    uint32_t angular_order=4;
    uint32_t shadow_page_budget_mib=16;
    uint32_t solar_cache_mib=32;
    uint32_t solar_tiles=256,solar_max_candidates=24;
    uint32_t solar_subdivision=3;
    uint32_t max_iterations=32;
    uint32_t refinement_ray_budget=3000000;
    double residual_tolerance=1.e-4;
    uint32_t visibility_budget_mib=512;
};
struct Stats {
    uint64_t triangles=0, samples=0, overflow_columns=0, dropped_pairs=0, dropped_patches=0;
    uint32_t directions=0, patches=0, native_patches=0, coefficients=0, max_probe=1;
    uint64_t coverage_seeds=0, seed_budget_misses=0, seed_subdivision_limits=0, unresolved_seeds=0;
    uint64_t geometry_supports=0,integrated_seeds=0,refinement_rays=0,refinement_unmapped=0,refinement_skipped=0;
    uint64_t scaled_rows=0,charts=0,mass_pieces=0,solar_quadrature_rays=0;
    double mass_error=0.;
    uint64_t basis_node_bound=0,constant_charts=0,coarsened_charts=0;
    double basis_scale=1.;
    uint64_t compressed_pairs=0,far_blocks=0;
    double max_block_error=0.;
    double geometry_area=0.,projected_area=0.;
    uint64_t unmapped_sun_samples=0,coincident_layers=0;
    uint64_t visibility_triangles=0,visibility_bytes=0;
    bool visibility_available=false;
    double max_row=0.;
    uint32_t shadow_pages=0,shadow_candidates=0;
    uint64_t solar_complete_tiles=0,solar_overflow_tiles=0,solar_candidate_indices=0,solar_branches=0;
    std::array<uint32_t,2> iterations{};
    std::array<double,2> residual{};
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
    double area=0.,sun=0.,geometry_area=0.;
    V position_sum{},normal_sum{},anchor{},anchor_normal{};
    double anchor_weight=0.;
    std::array<V,3> points{},point_normals{};
    uint32_t samples=0;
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
        // Count the exact balanced tree size without allocating any geometry.
        auto count_nodes=[](auto &&self,uint64_t n)->uint64_t{
            if(n<=16u)return 1u;
            return 1u+self(self,n/2u)+self(self,n-n/2u);
        };
        const uint64_t node_words=triangle_count?count_nodes(count_nodes,triangle_count)*2u:0u;
        const uint64_t bytes=vertex_count*sizeof(float4)+triangle_count*sizeof(uint4)+node_words*sizeof(float4);
        std::fprintf(stderr,"GST: original visibility requires %.2f MiB (budget %.2f MiB), %llu vertices, %llu triangles\n",
            double(bytes)/1048576.,double(budget)/1048576.,
            (unsigned long long)vertex_count,(unsigned long long)triangle_count);
        if(!vertex_count||!triangle_count||vertex_count>UINT32_MAX||
           triangle_count>16777215u||bytes>budget)return false;
        vertices.reserve(size_t(vertex_count));
        triangles.reserve(size_t(triangle_count));
        nodes.reserve(size_t(node_words));
        return true;
    }
    bool finish(double cell){
        if(triangles.empty())return false;
        // Exact position welding. Visibility uses geometric triangles, so
        // sharing identical world-space positions changes no surface or material.
        // Sort an index array, then rewrite the triangle indices. No quantization.
        std::vector<uint32_t> order(vertices.size()),remap(vertices.size());
        for(uint32_t i=0;i<order.size();++i)order[i]=i;
        auto less=[&](uint32_t a,uint32_t b){
            const auto &x=vertices[a],&y=vertices[b];
            if(x.x!=y.x)return x.x<y.x;if(x.y!=y.y)return x.y<y.y;
            if(x.z!=y.z)return x.z<y.z;return a<b;
        };
        std::sort(order.begin(),order.end(),less);
        std::vector<float4> unique;
        for(uint32_t i:order){
            const auto &p=vertices[i];
            if(unique.empty()||p.x!=unique.back().x||p.y!=unique.back().y||p.z!=unique.back().z)
                unique.push_back(p);
            remap[i]=uint32_t(unique.size()-1u);
        }
        for(auto &t:triangles){t.x=remap[t.x];t.y=remap[t.y];t.z=remap[t.z];}
        std::fprintf(stderr,"GST: exact visibility vertex welding %zu -> %zu\n",vertices.size(),unique.size());
        vertices.swap(unique);
        std::vector<float4>().swap(unique);
        std::vector<uint32_t>().swap(order);std::vector<uint32_t>().swap(remap);
        build_node(0u,uint32_t(triangles.size()),std::max(cell*2.e-6,1.e-8));
        return true;
    }
    struct CpuHit { double distance; V normal; uint32_t material=invalid; bool hit=false; };
    CpuHit trace_cpu(V o,V d,double limit,double eps,bool any_hit=false)const{
        CpuHit result{limit,{},invalid,false};
        if(nodes.empty())return result;
        auto safe=[](double x){return std::abs(x)<1.e-15?std::copysign(1.e-15,x):x;};
        V inv{1./safe(d.x),1./safe(d.y),1./safe(d.z)};
        for(uint32_t node=0;node<nodes.size()/2u;){
            const auto &lo=nodes[node*2u],&hi=nodes[node*2u+1u];
            V l{(lo.x-o.x)*inv.x,(lo.y-o.y)*inv.y,(lo.z-o.z)*inv.z};
            V h{(hi.x-o.x)*inv.x,(hi.y-o.y)*inv.y,(hi.z-o.z)*inv.z};
            V mn=low(l,h),mx=high(l,h);
            double t0=std::max({mn.x,mn.y,mn.z,eps}),t1=std::min({mx.x,mx.y,mx.z,result.distance});
            if(t0>t1){node=lo.w<0.f?node+1u:uint32_t(hi.w);continue;}
            if(lo.w<0.f){
                uint32_t first=uint32_t(-lo.w)-1u,count=uint32_t(hi.w);
                for(uint32_t k=0;k<count;++k){
                    const auto &t=triangles[first+k];
                    V a=point(vertices[t.x]),e1=point(vertices[t.y])-a,e2=point(vertices[t.z])-a;
                    V h=cross(d,e2);double det=dot(e1,h);
                    if(std::abs(det)<1.e-20)continue;
                    V q=o-a;double u=dot(q,h)/det;
                    if(u< -1.e-9||u>1.+1.e-9)continue;
                    V r=cross(q,e1);double v=dot(d,r)/det;
                    if(v< -1.e-9||u+v>1.+1.e-9)continue;
                    double z=dot(e2,r)/det;
                    if(z<=eps||z>=result.distance)continue;
                    V normal=unit(cross(e1,e2));if(dot(normal,d)>0.)normal=normal*(-1.);
                    result={z,normal,t.w,true};
                    if(any_hit)return result;
                }
            }
            ++node;
        }
        return result;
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
    std::vector<uint32_t> row,col,block_row,block_nodes,incident_row,incident_side;
    std::vector<float> block_weights,incident_weights;
    std::vector<float> value;
    std::vector<float4> rho,emission,source_rho,source_emission;
    Visibility visibility;
    std::vector<float> injection,quality;
    std::vector<float4> basis_meta;
    std::vector<float> shadow_depth,shadow_fine;
    std::vector<uint32_t> shadow_pages,solar_indices;
    std::vector<uint4> solar_beams;
    std::array<Projection,4> solar_projections;
    Projection shadow_projection;

    // Matrix-free hierarchical far-field compression. Each accepted block
    // uses W_ij = row_i * col_j / total. This preserves all endpoint row
    // masses and reciprocity. The Frobenius test includes implicit zeros,
    // so sparsely visible blocks are not falsely classified as low rank.
    void compress_far(std::vector<std::pair<uint64_t,double>> &edges){
        struct Incident {uint32_t node,side;float weight;};
        std::vector<Incident> incident;
        block_row.push_back(0u);
        for(uint32_t level:{3u,2u,1u}){
            const uint32_t width=1u<<level,mask=width-1u,slots=width*width;
            struct Group{
                V lo{1.e300,1.e300,1.e300},hi{-1.e300,-1.e300,-1.e300};
                V center{};double radius=0.;uint32_t count=0;
            };
            std::vector<Group> groups;
            std::vector<uint32_t> group(patches.size()),slot(patches.size());
            std::unordered_map<uint64_t,uint32_t> map;
            for(uint32_t i=0;i<patches.size();++i){
                const auto &p=patches[i];
                uint32_t x=p.key&16383u,y=(p.key>>14u)&16383u,side=(p.key>>28u)&1u;
                uint64_t k=(uint64_t(p.material)<<32)|node_key(x>>level,y>>level,side);
                auto [it,new_group]=map.emplace(k,uint32_t(groups.size()));
                if(new_group)groups.emplace_back();
                uint32_t id=it->second;group[i]=id;slot[i]=(y&mask)*width+(x&mask);
                auto &g=groups[id];++g.count;
                double grid_scale=double(material(p.material).grid.w);
                double pad=grid_scale>0.?2./grid_scale:cell;
                V q=p.anchor;
                g.lo=Visibility::low(g.lo,q-V{pad,pad,pad});
                g.hi=Visibility::high(g.hi,q+V{pad,pad,pad});
            }
            std::unordered_map<uint64_t,uint32_t>().swap(map);
            for(auto &g:groups){g.center=(g.lo+g.hi)*.5;V h=g.hi-g.center;g.radius=std::sqrt(dot(h,h));}
            struct Candidate {uint64_t pair;uint32_t edge;};
            std::vector<Candidate> candidates;
            for(uint32_t e=0;e<edges.size();++e){
                auto [k,w]=edges[e];if(w<=0.)continue;
                uint32_t a=group[uint32_t(k>>32)],b=group[uint32_t(k)];
                if(a==b||groups[a].count<2u||groups[b].count<2u)continue;
                V delta=groups[a].center-groups[b].center;
                double reach=3.*(groups[a].radius+groups[b].radius);
                if(dot(delta,delta)<reach*reach)continue;
                if(a>b)std::swap(a,b);
                candidates.push_back({(uint64_t(a)<<32)|b,e});
            }
            std::sort(candidates.begin(),candidates.end(),[](auto a,auto b){
                return a.pair==b.pair?a.edge<b.edge:a.pair<b.pair;
            });
            for(size_t begin=0;begin<candidates.size();){
                size_t end=begin+1;
                while(end<candidates.size()&&candidates[end].pair==candidates[begin].pair)++end;
                if(end-begin<8u){begin=end;continue;}
                uint32_t a_group=uint32_t(candidates[begin].pair>>32);
                std::array<double,64> ra{},rb{};
                std::array<uint32_t,64> na{},nb{};
                double total=0.,norm2=0.;
                for(size_t k=begin;k<end;++k){
                    auto [key,w]=edges[candidates[k].edge];
                    uint32_t a=uint32_t(key>>32),b=uint32_t(key);
                    if(group[a]!=a_group)std::swap(a,b);
                    uint32_t x=slot[a],y=slot[b];
                    na[x]=a;nb[y]=b;ra[x]+=w;rb[y]+=w;total+=w;norm2+=w*w;
                }
                uint32_t ac=0,bc=0;double aa=0.,bb=0.,cross_term=0.;
                for(uint32_t i=0;i<slots;++i){
                    if(ra[i]>0.)++ac;if(rb[i]>0.)++bc;
                    aa+=ra[i]*ra[i];bb+=rb[i]*rb[i];
                }
                if(total<=1.e-30||ac<2u||bc<2u||2u*(end-begin)<=3u*(ac+bc)+4u){begin=end;continue;}
                for(size_t k=begin;k<end;++k){
                    auto [key,w]=edges[candidates[k].edge];
                    uint32_t a=uint32_t(key>>32),b=uint32_t(key);
                    if(group[a]!=a_group)std::swap(a,b);
                    cross_term+=w*ra[slot[a]]*rb[slot[b]]/total;
                }
                double error=std::sqrt(std::max(0.,norm2+aa*bb/(total*total)-2.*cross_term)/std::max(norm2,1.e-30));
                if(error>.015){begin=end;continue;}
                uint32_t sa=uint32_t(block_row.size()-1u),sb=sa+1u;
                auto append=[&](const auto &r,const auto &nodes,uint32_t opposite){
                    for(uint32_t i=0;i<slots;++i)if(r[i]>0.){
                        uint32_t n=nodes[i];
                        block_nodes.push_back(n);block_weights.push_back(float(r[i]/total));
                        incident.push_back({n,opposite,float(r[i]/patches[n].area)});
                    }
                    block_row.push_back(uint32_t(block_nodes.size()));
                };
                append(ra,na,sb);append(rb,nb,sa);
                for(size_t k=begin;k<end;++k)edges[candidates[k].edge].second=0.;
                stats.compressed_pairs+=end-begin;++stats.far_blocks;
                stats.max_block_error=std::max(stats.max_block_error,error);
                begin=end;
            }
        }
        edges.erase(std::remove_if(edges.begin(),edges.end(),[](auto e){return e.second<=0.;}),edges.end());
        std::sort(incident.begin(),incident.end(),[](auto a,auto b){
            return a.node==b.node?a.side<b.side:a.node<b.node;
        });
        incident_row.assign(patches.size()+1u,0u);
        for(auto i:incident){++incident_row[i.node+1u];incident_side.push_back(i.side);incident_weights.push_back(i.weight);}
        for(uint32_t i=0;i<patches.size();++i)incident_row[i+1u]+=incident_row[i];
        std::fprintf(stderr,"GST: %llu hierarchical far blocks compress %llu reciprocal pairs, max block L2 %.5g\n",
            (unsigned long long)stats.far_blocks,(unsigned long long)stats.compressed_pairs,stats.max_block_error);
    }
    // Conservative light-space beam cache. A beam stores all potentially
    // frontmost triangles, not a sampled depth. Uniformly covered beams have
    // a guaranteed lower bound on the front depth; triangles below that bound
    // cannot affect visibility of any receiver in the beam.
    void build_solar_cache(){
        const uint32_t tiles=cfg.solar_tiles,cap=cfg.solar_max_candidates;
        const size_t count=size_t(tiles)*tiles,all=count*4u;
        const float empty=-std::numeric_limits<float>::max();
        const double pad=std::max(cell*4.e-5,1.e-7);
        solar_beams.assign(all,make_uint4(std::bit_cast<uint32_t>(empty),
            std::bit_cast<uint32_t>(empty),0u,invalid));
        const size_t table_bytes=all*sizeof(uint4),budget=size_t(cfg.solar_cache_mib)*1048576u;
        if(!stats.visibility_available||table_bytes>=budget)return;
        // All child entries and triangle lists share one explicit memory budget.
        for(uint32_t k=0;k<4u;++k){
            const auto &p=solar_projections[k];
            const double dx=p.dx*p.size/tiles,dy=p.dy*p.size/tiles;
            std::vector<float> lower(count,empty),upper(count,empty);
            std::vector<uint32_t> lengths(count,0u),cursor(count,0u);
            // Use the very same scene-local float vertex positions as BVH.
            auto enumerate=[&](auto &&fn){
                for(uint32_t id=0;id<visibility.triangles.size();++id){
                    const auto &t=visibility.triangles[id];
                    V a=p.project(Visibility::point(visibility.vertices[t.x])+lo);
                    V b=p.project(Visibility::point(visibility.vertices[t.y])+lo);
                    V c=p.project(Visibility::point(visibility.vertices[t.z])+lo);
                    double lx=std::min({a.x,b.x,c.x}),hx=std::max({a.x,b.x,c.x});
                    double ly=std::min({a.y,b.y,c.y}),hy=std::max({a.y,b.y,c.y});
                    int x0=int(std::clamp(std::floor((lx-p.x0-pad)/dx),0.,double(tiles-1u)));
                    int x1=int(std::clamp(std::floor((hx-p.x0+pad)/dx),0.,double(tiles-1u)));
                    int y0=int(std::clamp(std::floor((ly-p.y0-pad)/dy),0.,double(tiles-1u)));
                    int y1=int(std::clamp(std::floor((hy-p.y0+pad)/dy),0.,double(tiles-1u)));
                    double zmax=std::max({a.z,b.z,c.z})+pad;
                    double det=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
                    // Degenerate projected triangles cannot block a parallel ray.
                    if(std::abs(det)<1.e-20)continue;
                    for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x)
                        fn(size_t(y)*tiles+x,id,x,y,a,b,c,det,zmax);
                }
            };
            enumerate([&](size_t tile,uint32_t,int x,int y,V a,V b,V c,double det,double zmax){
                upper[tile]=std::max(upper[tile],float(zmax));
                // A lower bound is valid only when ONE opaque triangle covers
                // the entire expanded tile. Corner agreement alone between
                // different triangles is not sufficient.
                double zmin=1.e300;
                bool covers=true;
                for(uint32_t j=0;j<4u;++j){
                    double px=p.x0+(x+double(j&1u))*dx+((j&1u)?pad:-pad);
                    double py=p.y0+(y+double(j>>1u))*dy+((j&2u)?pad:-pad);
                    double u=((px-a.x)*(c.y-a.y)-(py-a.y)*(c.x-a.x))/det;
                    double v=((b.x-a.x)*(py-a.y)-(b.y-a.y)*(px-a.x))/det;
                    if(u<1.e-7||v<1.e-7||u+v>1.-1.e-7){covers=false;break;}
                    zmin=std::min(zmin,a.z+u*(b.z-a.z)+v*(c.z-a.z));
                }
                if(covers)lower[tile]=std::max(lower[tile],float(zmin-pad));
            });
            enumerate([&](size_t tile,uint32_t,int,int,V,V,V,double,double zmax){
                if(zmax>=lower[tile]&&lengths[tile]<=1024u)++lengths[tile];
            });
            // Complete small lists first. Overflow is never silently truncated.
            std::vector<uint32_t> order(count);
            for(uint32_t i=0;i<count;++i)order[i]=i;
            std::sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){
                return lengths[a]==lengths[b]?a<b:lengths[a]<lengths[b];
            });
            size_t used=solar_beams.size()*sizeof(uint4)+solar_indices.size()*sizeof(uint32_t);
            size_t limit=used+(budget-used)/(4u-k);
            auto room=[&](size_t bytes){
                return solar_beams.size()*sizeof(uint4)+solar_indices.size()*sizeof(uint32_t)+bytes<=limit;
            };
            std::vector<uint32_t> gather_offset(count,invalid),gather_ids;
            constexpr size_t scratch_limit=2u*1024u*1024u;
            for(uint32_t i:order){
                auto &entry=solar_beams[k*count+i];
                entry=make_uint4(std::bit_cast<uint32_t>(lower[i]),std::bit_cast<uint32_t>(upper[i]),0u,invalid);
                if(lengths[i]<=cap&&room(size_t(lengths[i])*sizeof(uint32_t))){
                    entry.z=uint32_t(solar_indices.size());entry.w=lengths[i];
                    solar_indices.resize(solar_indices.size()+lengths[i]);
                    ++stats.solar_complete_tiles;
                }else if(lengths[i]<=1024u&&gather_ids.size()+lengths[i]<=scratch_limit){
                    gather_offset[i]=uint32_t(gather_ids.size());
                    gather_ids.resize(gather_ids.size()+lengths[i]);
                }
            }
            enumerate([&](size_t tile,uint32_t id,int,int,V,V,V,double,double zmax){
                auto entry=solar_beams[k*count+tile];
                if(zmax<lower[tile])return;
                if(entry.w!=invalid){
                    uint32_t at=cursor[tile]++;
                    if(at>=entry.w)throw std::runtime_error("GST solar beam count mismatch");
                    solar_indices[entry.z+at]=id;
                }else if(gather_offset[tile]!=invalid){
                    uint32_t at=cursor[tile]++;
                    if(at>=lengths[tile])throw std::runtime_error("GST solar beam refinement count mismatch");
                    gather_ids[gather_offset[tile]+at]=id;
                }
            });
            for(size_t i=0;i<count;++i){
                auto entry=solar_beams[k*count+i];
                if(entry.w!=invalid&&cursor[i]!=entry.w)throw std::runtime_error("GST incomplete solar beam");
                if(gather_offset[i]!=invalid&&cursor[i]!=lengths[i])throw std::runtime_error("GST incomplete refinement source");
            }
            struct Caster{uint32_t id;V a,b,c;double lx,hx,ly,hy,zmax,det;};
            auto subdivide=[&](auto &&self,uint32_t index,const std::vector<Caster> &parent,
                               double x,double y,double w,double h,float inherited,uint32_t level)->void{
                std::vector<Caster> list;list.reserve(parent.size());
                float low=inherited,high=empty;
                for(const auto &c:parent){
                    if(c.hx<x-pad||c.lx>x+w+pad||c.hy<y-pad||c.ly>y+h+pad||c.zmax<low)continue;
                    high=std::max(high,float(c.zmax));list.push_back(c);
                    bool covers=true;double zmin=1.e300;
                    for(uint32_t j=0;j<4u;++j){
                        double px=x+((j&1u)?w+pad:-pad),py=y+((j&2u)?h+pad:-pad);
                        double u=((px-c.a.x)*(c.c.y-c.a.y)-(py-c.a.y)*(c.c.x-c.a.x))/c.det;
                        double v=((c.b.x-c.a.x)*(py-c.a.y)-(c.b.y-c.a.y)*(px-c.a.x))/c.det;
                        if(u<1.e-7||v<1.e-7||u+v>1.-1.e-7){covers=false;break;}
                        zmin=std::min(zmin,c.a.z+u*(c.b.z-c.a.z)+v*(c.c.z-c.a.z));
                    }
                    if(covers)low=std::max(low,float(zmin-pad));
                }
                list.erase(std::remove_if(list.begin(),list.end(),[&](const Caster &c){return c.zmax<low;}),list.end());
                // Inherited front-depth bounds may exceed the depth of every
                // surviving candidate. Retain the parent front bound in high.
                high=std::max(high,low);
                solar_beams[index]=make_uint4(std::bit_cast<uint32_t>(low),std::bit_cast<uint32_t>(high),0u,invalid);
                if(list.size()<=cap&&room(list.size()*sizeof(uint32_t))){
                    solar_beams[index].z=uint32_t(solar_indices.size());
                    solar_beams[index].w=uint32_t(list.size());
                    for(auto &c:list)solar_indices.push_back(c.id);
                    ++stats.solar_complete_tiles;return;
                }
                if(level>=cfg.solar_subdivision||!room(4u*sizeof(uint4))){
                    ++stats.solar_overflow_tiles;return;
                }
                uint32_t child=uint32_t(solar_beams.size());
                solar_beams.resize(solar_beams.size()+4u);
                solar_beams[index].z=child;solar_beams[index].w=beam_branch;++stats.solar_branches;
                for(uint32_t j=0;j<4u;++j)
                    self(self,child+j,list,x+((j&1u)?w*.5:0.),y+((j&2u)?h*.5:0.),w*.5,h*.5,low,level+1u);
            };
            for(uint32_t i:order){
                uint32_t index=uint32_t(k*count+i);
                if(solar_beams[index].w!=invalid)continue;
                if(gather_offset[i]==invalid||!room(4u*sizeof(uint4))){++stats.solar_overflow_tiles;continue;}
                std::vector<Caster> casters;casters.reserve(lengths[i]);
                for(uint32_t j=0;j<lengths[i];++j){
                    uint32_t id=gather_ids[gather_offset[i]+j];auto &t=visibility.triangles[id];
                    V a=p.project(Visibility::point(visibility.vertices[t.x])+lo);
                    V b=p.project(Visibility::point(visibility.vertices[t.y])+lo);
                    V c=p.project(Visibility::point(visibility.vertices[t.z])+lo);
                    double det=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
                    if(std::abs(det)<1.e-20)continue;
                    casters.push_back({id,a,b,c,std::min({a.x,b.x,c.x}),std::max({a.x,b.x,c.x}),
                        std::min({a.y,b.y,c.y}),std::max({a.y,b.y,c.y}),std::max({a.z,b.z,c.z})+pad,det});
                }
                // Root already has conservative bounds computed from all
                // triangles. Refine its unresolved region into four children.
                uint32_t child=uint32_t(solar_beams.size());solar_beams.resize(solar_beams.size()+4u);
                solar_beams[index].z=child;solar_beams[index].w=beam_branch;++stats.solar_branches;
                double x=p.x0+(i%tiles)*dx,y=p.y0+(i/tiles)*dy;
                for(uint32_t j=0;j<4u;++j)
                    subdivide(subdivide,child+j,casters,x+((j&1u)?dx*.5:0.),y+((j&2u)?dy*.5:0.),dx*.5,dy*.5,lower[i],1u);
            }
        }
        stats.solar_candidate_indices=solar_indices.size();
        std::fprintf(stderr,"GST: solar beams %llu complete / %llu overflow; %.2f MiB\n",
            (unsigned long long)stats.solar_complete_tiles,(unsigned long long)stats.solar_overflow_tiles,
            double(solar_beams.size()*sizeof(uint4)+solar_indices.size()*sizeof(uint32_t))/1048576.);
    }
    const Material &material(uint32_t id) const {
        return materials[id<materials.size()-1?id:materials.size()-1];
    }
    static double component(V p,uint32_t i){return i==0?p.x:i==1?p.y:p.z;}
    struct Basis {std::array<uint32_t,3> key;std::array<double,3> weight;};
    static uint32_t node_key(uint32_t x,uint32_t y,uint32_t side){
        return x|(y<<14u)|(side<<28u);
    }
    V chart_coordinate(V p,uint32_t domain)const{
        const auto &m=material(domain);
        V local=p-lo-V{m.grid.x,m.grid.y,m.grid.z};
        uint32_t a=uint32_t(m.orientation.w);
        return {component(local,(a+1u)%3u)*m.grid.w,component(local,(a+2u)%3u)*m.grid.w,0.};
    }
    Basis basis(V p,V n,uint32_t domain)const{
        const auto &m=material(domain);
        V g=chart_coordinate(p,domain);
        g.x=std::clamp(g.x,0.,16382.999999);
        g.y=std::clamp(g.y,0.,16382.999999);
        uint32_t x=uint32_t(std::floor(g.x)),y=uint32_t(std::floor(g.y));
        double u=g.x-x,v=g.y-y;
        uint32_t side=dot(n,V{m.orientation.x,m.orientation.y,m.orientation.z})<0.?1u:0u;
        if(u>=v)return {{node_key(x,y,side),node_key(x+1u,y,side),node_key(x+1u,y+1u,side)},{1.-u,u-v,v}};
        return {{node_key(x,y,side),node_key(x,y+1u,side),node_key(x+1u,y+1u,side)},{1.-v,v-u,u}};
    }
    // Clip an original 3D triangle by the chart lattice cells and diagonals.
    // On each clipped polygon every nodal hat is affine. Triangle-fan
    // centroid integration is exact for its surface mass (degree one).
    template<class Emit>void integrate_mass(const Triangle &tri,Emit &&emit){
        V nn=cross(tri.b-tri.a,tri.c-tri.a);
        double area2=dot(nn,nn);
        if(!finite(tri.a)||!finite(tri.b)||!finite(tri.c)||area2<1.e-30)return;
        V n=unit(nn);
        V ga=chart_coordinate(tri.a,tri.material),gb=chart_coordinate(tri.b,tri.material),gc=chart_coordinate(tri.c,tri.material);
        int x0=int(std::max(0.,std::floor(std::min({ga.x,gb.x,gc.x}))));
        int y0=int(std::max(0.,std::floor(std::min({ga.y,gb.y,gc.y}))));
        int x1=int(std::min(16382.,std::floor(std::max({ga.x,gb.x,gc.x}))));
        int y1=int(std::min(16382.,std::floor(std::max({ga.y,gb.y,gc.y}))));
        struct Poly {std::array<V,12> p{};uint32_t count=0;};
        auto clip=[&](Poly poly,auto distance){
            Poly out;
            for(uint32_t i=0;i<poly.count;++i){
                V a=poly.p[i],b=poly.p[(i+1u)%poly.count];
                double da=distance(a),db=distance(b);
                bool ina=da>=0.,inb=db>=0.;
                if(ina)out.p[out.count++]=a;
                if(ina!=inb)out.p[out.count++]=a+(b-a)*(da/(da-db));
            }
            return out;
        };
        auto integrate=[&](Poly p){
            if(p.count<3u)return;
            for(uint32_t j=1u;j+1u<p.count;++j){
                V a=p.p[0],b=p.p[j],c=p.p[j+1u],v=cross(b-a,c-a);
                double area=.5*std::sqrt(dot(v,v));
                if(area<=1.e-30)continue;
                V q=(a+b+c)*(1./3.);
                emit(q,n,area);++stats.mass_pieces;
            }
        };
        // Most original detailed triangles are entirely inside one nodal
        // triangle. Avoid polygon clipping for those.
        auto ba=basis(tri.a,n,tri.material),bb=basis(tri.b,n,tri.material),bc=basis(tri.c,n,tri.material);
        if(ba.key==bb.key&&ba.key==bc.key){
            emit((tri.a+tri.b+tri.c)*(1./3.),n,.5*std::sqrt(area2));++stats.mass_pieces;return;
        }
        Poly input;input.p[0]=tri.a;input.p[1]=tri.b;input.p[2]=tri.c;input.count=3;
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
            auto p=clip(input,[&](V a){return chart_coordinate(a,tri.material).x-x;});
            p=clip(p,[&](V a){return x+1.-chart_coordinate(a,tri.material).x;});
            p=clip(p,[&](V a){return chart_coordinate(a,tri.material).y-y;});
            p=clip(p,[&](V a){return y+1.-chart_coordinate(a,tri.material).y;});
            if(p.count<3u)continue;
            auto diagonal=[&](V a){V g=chart_coordinate(a,tri.material);return (g.x-x)-(g.y-y);};
            integrate(clip(p,diagonal));
            integrate(clip(p,[&](V a){return -diagonal(a);}));
        }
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
    void raster(const Projection &p,const Visit &visit,HitFn &&hit,
                const uint32_t *pages=nullptr) const {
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
            // A sparse 64x64 fine page is visited only if resident.
            // Avoid scanning empty regions of the virtual texture.
            const int tile=pages?64:int(p.size);
            for(int ty=y0/tile;ty<=y1/tile&&y0<=y1;++ty)
            for(int tx=x0/tile;tx<=x1/tile&&x0<=x1;++tx){
            if(pages&&pages[ty*(p.size/64u)+tx]==invalid)continue;
            for(int y=std::max(y0,ty*tile);y<=std::min(y1,(ty+1)*tile-1);++y)
            for(int x=std::max(x0,tx*tile);x<=std::min(x1,(tx+1)*tile-1);++x){
                double px=p.x0+(x+.5)*p.dx,py=p.y0+(y+.5)*p.dy;
                double u=((px-a.x)*acy-(py-a.y)*acx)/det;
                double v=(abx*(py-a.y)-aby*(px-a.x))/det;
                if(u<-1.e-9||v<-1.e-9||u+v>1.+1.e-9)continue;
                double z=a.z+u*(b.z-a.z)+v*(c.z-a.z);
                V world=p.center+p.u*px+p.v*py+p.d*z;
                hit(uint32_t(y)*p.size+uint32_t(x),float(z),0u,t.material,facing>0.,n,world);
            }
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
           config.shadow<8||config.shadow>2048||config.shadow%8u!=0u||config.layers<2||config.layers>64||
           config.max_patches<1||config.max_patches>1048576||config.max_pairs<1||
           config.max_pairs>6000000||(config.angular_order<2||config.angular_order>4))
            throw std::runtime_error("GST invalid transport limits");
        t.cell=std::max({high.x-low.x,high.y-low.y,high.z-low.z,1.e-4})/config.cells;
        t.materials=std::move(mats);t.materials.emplace_back();
        std::unordered_map<uint64_t,uint32_t> ids;
        std::unordered_map<uint64_t,double> edges;
        edges.reserve(std::min(config.max_pairs,100000u));
        auto get_patch=[&](uint32_t key,uint32_t m) {
            const uint64_t k=(uint64_t(m)<<32)|key;
            auto it=ids.find(k);if(it!=ids.end())return it->second;
            if(t.patches.size()>=config.max_patches)throw std::runtime_error("GST internal error: preflight P1 node bound violated");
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
        // Chart bounds and orientation are measured from actual transformed
        // original triangles, independently for each instance.
        visit([&](const Triangle &tri){
            ++t.stats.triangles;
            if(tri.material>=t.materials.size()-1u)throw std::runtime_error("GST bad chart domain");
            auto &m=t.materials[tri.material];
            V n=cross(tri.b-tri.a,tri.c-tri.a);
            double area=.5*std::sqrt(dot(n,n));
            if(!std::isfinite(area)||area<=1.e-30)return;
            if(m.area==0.)m.normal=unit(n);
            m.area+=area;
            m.low=Visibility::low(m.low,Visibility::low(tri.a,Visibility::low(tri.b,tri.c)));
            m.high=Visibility::high(m.high,Visibility::high(tri.a,Visibility::high(tri.b,tri.c)));
        });
        // Allocate resolution before constructing any nodal mass. The old
        // per-chart step had no global bound and could exhaust the node table
        // on a highly segmented model even when most charts were tiny.
        struct ChartPlan {uint32_t id,axis;double base,coarse,area;bool linear=true;};
        std::vector<ChartPlan> plans;plans.reserve(t.materials.size());
        double input_area=0.;
        for(uint32_t id=0;id<t.materials.size();++id){
            auto &m=t.materials[id];
            if(m.area<=0.){
                m.grid=make_float4(0.f,0.f,0.f,0.f);
                m.orientation=make_float4(0.f,1.f,0.f,1.f);
                continue;
            }
            ++t.stats.charts;input_area+=m.area*2.;
            V span=m.high-m.low;
            uint32_t a=axis(m.normal)/2u;
            double size=std::max(component(span,(a+1u)%3u),component(span,(a+2u)%3u));
            double base=std::max(t.cell*.125,std::min(t.cell*.5,std::max(size*.25,t.cell*.125)));
            base=std::max(base,size/16000.);
            // With a step >= twice the chart span, the chart fits in a
            // single lattice cell, at most eight nodes for both sides.
            plans.push_back({id,a,base,std::max(base,2.*size),m.area,true});
            m.orientation=vec4(m.normal,float(a));
        }
        // A constant chart is the degenerate grid (scale zero). Both CPU
        // and shader basis functions then evaluate exactly node (0,0)
        // on the selected side. No chart is merged, dropped or borrowed.
        auto grid_for=[&](const ChartPlan &p,double multiplier){
            const auto &m=t.materials[p.id];
            if(!p.linear)return make_float4(0.f,0.f,0.f,0.f);
            double step=std::min(p.coarse,p.base*multiplier);
            V q=m.low-t.lo;
            auto origin=[&](double v){
                return std::nextafter(float(v-step*1.e-3),-std::numeric_limits<float>::infinity());
            };
            return make_float4(origin(q.x),origin(q.y),origin(q.z),float(1./step));
        };
        auto node_bound=[&](const ChartPlan &p,double multiplier)->uint64_t{
            if(!p.linear)return 2u;
            const auto &m=t.materials[p.id];
            auto g=grid_for(p,multiplier);
            V upper=m.high-t.lo-V{g.x,g.y,g.z};
            double x=std::clamp(component(upper,(p.axis+1u)%3u)*double(g.w),0.,16382.999999);
            double y=std::clamp(component(upper,(p.axis+2u)%3u)*double(g.w),0.,16382.999999);
            // Every nonzero basis function is on the containing cell's
            // corners. Bounding the whole chart rectangle is conservative;
            // it may reserve more nodes than the actual occupied triangles.
            return 2ull*(uint64_t(std::floor(x))+2u)*(uint64_t(std::floor(y))+2u);
        };
        auto total_bound=[&](double multiplier){
            uint64_t total=0;
            for(const auto &p:plans)total+=node_bound(p,multiplier);
            return total;
        };
        const uint64_t budget=config.max_patches;
        const double coarsest=1.e12;
        uint64_t minimum=2ull*plans.size();
        if(minimum>budget){
            std::fprintf(stderr,"GST: %zu distinct surface charts require at least %llu two-sided constant nodes; budget %llu\n",
                plans.size(),(unsigned long long)minimum,(unsigned long long)budget);
            throw std::runtime_error("GST chart count exceeds even the minimum two-sided basis budget");
        }
        // Preserve P1 on all charts whenever possible. If even one cell
        // per chart exceeds the cap, give larger charts priority and retain
        // a separate constant basis for the remaining small charts.
        if(total_bound(coarsest)>budget){
            std::sort(plans.begin(),plans.end(),[](const auto &a,const auto &b){
                return a.area==b.area?a.id<b.id:a.area>b.area;
            });
            uint64_t used=minimum;
            for(auto &p:plans){
                uint64_t extra=node_bound(p,coarsest)-2u;
                if(extra<=budget-used)used+=extra;
                else p.linear=false;
            }
        }
        // Find the finest globally affordable scale. Doubling/bisection
        // chooses a common coarsening factor, with small charts clamped
        // to their one-cell resolution rather than vanishing.
        double multiplier=1.;
        if(total_bound(multiplier)>budget){
            double low_scale=1.,high_scale=2.;
            while(high_scale<coarsest&&total_bound(high_scale)>budget)
                high_scale=std::min(coarsest,high_scale*2.);
            for(uint32_t i=0;i<32u;++i){
                double mid=(low_scale+high_scale)*.5;
                if(total_bound(mid)<=budget)high_scale=mid;else low_scale=mid;
            }
            multiplier=high_scale;
        }
        t.stats.basis_scale=multiplier;
        t.stats.basis_node_bound=total_bound(multiplier);
        if(t.stats.basis_node_bound>budget)throw std::runtime_error("GST basis allocation could not satisfy node budget");
        for(const auto &p:plans){
            t.materials[p.id].grid=grid_for(p,multiplier);
            if(!p.linear)++t.stats.constant_charts;
            else if(multiplier>1.&&std::min(p.coarse,p.base*multiplier)>p.base*(1.+1.e-6))
                ++t.stats.coarsened_charts;
        }
        for(const auto &m:t.materials){
            t.basis_meta.push_back(m.grid);t.basis_meta.push_back(m.orientation);
        }
        std::fprintf(stderr,"GST: basis preflight %zu charts, %llu/%u maximum nodes, scale %.4g, %llu coarsened P1 charts, %llu constant charts\n",
            plans.size(),(unsigned long long)t.stats.basis_node_bound,config.max_patches,multiplier,
            (unsigned long long)t.stats.coarsened_charts,(unsigned long long)t.stats.constant_charts);
        ids.reserve(size_t(t.stats.basis_node_bound));
        t.patches.reserve(size_t(t.stats.basis_node_bound));
        std::vector<ChartPlan>().swap(plans);
        // Geometry-first exact lumped P1 mass. All nonzero supports are
        // participants in the same reciprocal transport solve.
        visit([&](const Triangle &tri){
            t.integrate_mass(tri,[&](V p,V n,double area){
                for(uint32_t side=0;side<2u;++side){
                    V nn=side?n*(-1.):n;
                    auto b=t.basis(p,nn,tri.material);
                    for(uint32_t j=0;j<3u;++j){
                        double w=b.weight[j]*area;
                        if(w<=1.e-30)continue;
                        uint32_t id=get_patch(b.key[j],tri.material);
                        if(id==invalid)continue;
                        auto &patch=t.patches[id];
                        patch.geometry_area+=w;
                        patch.position_sum=patch.position_sum+(p-t.lo)*w;
                        patch.normal_sum=patch.normal_sum+nn*w;
                        if(b.weight[j]>patch.anchor_weight){
                            patch.anchor=p-t.lo;patch.anchor_normal=nn;patch.anchor_weight=b.weight[j];
                        }
                        // Deterministic weighted reservoir samples of the
                        // actual nodal mass; no centroid may float off surface.
                        uint32_t serial=++patch.samples;
                        for(uint32_t k=0;k<3u;++k){
                            uint32_t h=hash(serial+k*0x9e3779b9u,id+1u);
                            if(serial==1u||double(h)/4294967296.<w/patch.geometry_area){
                                patch.points[k]=p-t.lo;patch.point_normals[k]=nn;
                            }
                        }
                    }
                }
            });
        });
        if(t.patches.size()>t.stats.basis_node_bound)throw std::runtime_error("GST basis preflight count mismatch");
        if(t.patches.empty())throw std::runtime_error("GST empty P1 basis");
        double mass=0.;
        for(auto &p:t.patches){p.area=p.geometry_area;mass+=p.area;}
        t.stats.geometry_area=mass;t.stats.geometry_supports=t.patches.size();
        t.stats.native_patches=uint32_t(t.patches.size());
        t.stats.mass_error=std::abs(mass-input_area)/std::max(input_area,1.e-30);
        if(t.stats.mass_error>1.e-5)throw std::runtime_error("GST P1 mass conservation failure");
        std::fprintf(stderr,"GST: %llu surface charts, %zu budgeted basis nodes, %llu mass pieces, relative mass error %.8g\n",
            (unsigned long long)t.stats.charts,t.patches.size(),(unsigned long long)t.stats.mass_pieces,t.stats.mass_error);
        t.quality.assign(t.patches.size(),0.f);
        std::vector<double> projected_mass(t.patches.size(),0.);
        auto existing=[&](uint32_t key,uint32_t domain){
            auto it=ids.find((uint64_t(domain)<<32)|key);
            return it==ids.end()?invalid:it->second;
        };
        struct Hit {float z,nx,ny,nz;uint32_t material;bool front;};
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
                hits[size_t(px)*config.layers+n++]={z,float(normal.x),float(normal.y),float(normal.z),m,f};
            });
            for(size_t px=0;px<pixels;++px){
                if(overflow[px]){++t.stats.overflow_columns;continue;}
                auto *h=hits.data()+px*config.layers;
                uint32_t n=counts[px];if(!n)continue;
                std::sort(h,h+n,[](const Hit &a,const Hit &b){
                    return a.z==b.z?a.material<b.material:a.z<b.z;
                });
                struct Endpoint{uint32_t node;double weight;};
                struct Layer{std::array<Endpoint,192> positive{},negative{};uint32_t np=0,nn=0;};
                Layer previous{},current{};
                const double x=p.x0+(double(px%p.size)+.5)*p.dx;
                const double y=p.y0+(double(px/p.size)+.5)*p.dy;
                for(uint32_t first=0;first<n;){
                    uint32_t last=first+1;
                    double tol=std::max(t.cell*1.e-6,std::abs(double(h[first].z))*4.e-7);
                    while(last<n&&double(h[last].z)-h[first].z<=tol)++last;
                    current.np=current.nn=0;
                    uint32_t unique=0;
                    for(uint32_t j=first;j<last;++j){
                        if(j>first&&h[j].material==h[j-1].material)continue;
                        ++unique;++t.stats.samples;
                        V world=p.center+p.u*x+p.v*y+p.d*double(h[j].z);
                        V normal{h[j].nx,h[j].ny,h[j].nz};if(!h[j].front)normal=normal*(-1.);
                        auto add=[&](auto &list,uint32_t &count,V nn){
                            auto b=t.basis(world,nn,h[j].material);
                            for(uint32_t k=0;k<3u;++k){
                                if(b.weight[k]<=1.e-12)continue;
                                uint32_t node=existing(b.key[k],h[j].material);
                                if(node==invalid){++t.stats.refinement_unmapped;continue;}
                                list[count++]={node,b.weight[k]};
                            }
                        };
                        add(current.positive,current.np,normal);
                        add(current.negative,current.nn,normal*(-1.));
                    }
                    if(unique>1u)++t.stats.coincident_layers;
                    double factor=1./std::max(1u,unique);
                    for(uint32_t j=0;j<current.np;++j){
                        current.positive[j].weight*=factor;
                        projected_mass[current.positive[j].node]+=w*current.positive[j].weight;
                    }
                    for(uint32_t j=0;j<current.nn;++j){
                        current.negative[j].weight*=factor;
                        projected_mass[current.negative[j].node]+=w*current.negative[j].weight;
                    }
                    if(first!=0u)for(uint32_t i=0;i<previous.np;++i)
                        for(uint32_t j=0;j<current.nn;++j)
                            exchange(previous.positive[i].node,current.negative[j].node,
                                w*previous.positive[i].weight*current.negative[j].weight);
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
        // Four matched solar directions, dense coarse levels and sparse
        // static fine pages. Pages are selected by depth discontinuity and
        // curvature; unallocated pages explicitly fall back to coarse depth.
        // Fine resolution is 8x coarse; one page is 64x64 (8x8 coarse).
        t.shadow_projection=t.projection(sun_direction(),config.shadow);
        const auto &sp=t.shadow_projection;
        const uint32_t coarse=config.shadow,tiles=coarse/8u,fine=coarse*8u;
        const size_t sn=size_t(coarse)*coarse,tn=size_t(tiles)*tiles;
        const float empty=-std::numeric_limits<float>::max();
        t.shadow_depth.assign(sn*4u,empty);
        t.shadow_pages.assign(tn*4u,invalid);
        struct PageScore{double score;uint32_t id;};
        std::vector<PageScore> scores;
        for(uint32_t k=0;k<4u;++k){
            int sx=(k&1u)?1:-1,sy=(k&2u)?1:-1;
            auto p=t.projection(unit(sp.d+(sp.u*double(sx)+sp.v*double(sy))*.0023213),coarse);
            t.solar_projections[k]=p;
            float *depth=t.shadow_depth.data()+sn*k;
            t.raster(p,visit,[&](uint32_t px,float z,uint32_t,uint32_t,bool,V,V){
                depth[px]=std::max(depth[px],z);
            });
            // Sub-texel silhouettes can be entirely absent from the coarse
            // depth map. Score tiny potentially visible casters from original
            // geometry as well, instead of relying only on coarse gradients.
            std::vector<float> detail(tn,0.f);
            visit([&](const Triangle &tri){
                V a=p.project(tri.a),b=p.project(tri.b),c=p.project(tri.c);
                double x0=(std::min({a.x,b.x,c.x})-p.x0)/p.dx;
                double x1=(std::max({a.x,b.x,c.x})-p.x0)/p.dx;
                double y0=(std::min({a.y,b.y,c.y})-p.y0)/p.dy;
                double y1=(std::max({a.y,b.y,c.y})-p.y0)/p.dy;
                double width=x1-x0,height=y1-y0;
                if(!std::isfinite(width)||!std::isfinite(height)||width<1.e-7||height<1.e-7||
                   (width>4.&&height>4.)||x1<0.||y1<0.||x0>=coarse||y0>=coarse)return;
                uint32_t x=uint32_t(std::clamp(std::floor((x0+x1)*.5),0.,double(coarse-1u)));
                uint32_t y=uint32_t(std::clamp(std::floor((y0+y1)*.5),0.,double(coarse-1u)));
                const float front=depth[size_t(y)*coarse+x];
                if(std::max({a.z,b.z,c.z})<double(front)-t.cell*.10)return;
                auto &score=detail[size_t(y/8u)*tiles+x/8u];
                score=std::min(128.f,score+float(std::min(4.,1.+width*height)));
            });
            for(uint32_t ty=0;ty<tiles;++ty)for(uint32_t tx=0;tx<tiles;++tx){
                double score=detail[size_t(ty)*tiles+tx];
                for(uint32_t y=ty*8u;y<(ty+1u)*8u;++y)
                for(uint32_t x=tx*8u;x<(tx+1u)*8u;++x){
                    const float z=depth[size_t(y)*coarse+x];
                    auto compare=[&](uint32_t xx,uint32_t yy){
                        const float q=depth[size_t(yy)*coarse+xx];
                        if((z==empty)!=(q==empty))score+=4.;
                        else if(z!=empty)score+=std::min(4.,std::abs(double(z)-q)/std::max(t.cell*.02,1.e-10));
                    };
                    if(x+1u<coarse)compare(x+1u,y);
                    if(y+1u<coarse)compare(x,y+1u);
                }
                if(score>0.)scores.push_back({score,uint32_t(k*tn+ty*tiles+tx)});
            }
        }
        t.stats.shadow_candidates=uint32_t(scores.size());
        std::sort(scores.begin(),scores.end(),[](auto a,auto b){
            return a.score==b.score?a.id<b.id:a.score>b.score;
        });
        const uint32_t cap=uint32_t(size_t(config.shadow_page_budget_mib)*1048576u/(64u*64u*sizeof(float)));
        t.stats.shadow_pages=std::min(cap,uint32_t(scores.size()));
        for(uint32_t i=0;i<t.stats.shadow_pages;++i)t.shadow_pages[scores[i].id]=i;
        t.shadow_fine.assign(size_t(t.stats.shadow_pages)*4096u,empty);
        for(uint32_t k=0;k<4u;++k){
            auto p=t.solar_projections[k];p.size=fine;p.dx/=8.;p.dy/=8.;
            const uint32_t *pages=t.shadow_pages.data()+tn*k;
            t.raster(p,visit,[&](uint32_t px,float z,uint32_t,uint32_t,bool,V,V){
                uint32_t x=px%fine,y=px/fine;
                uint32_t page=pages[(y/64u)*tiles+x/64u];
                if(page==invalid)return;
                size_t id=size_t(page)*4096u+(y%64u)*64u+x%64u;
                t.shadow_fine[id]=std::max(t.shadow_fine[id],z);
            },pages);
            std::fprintf(stderr,"GST: solar map %u/4 complete\n",k+1u);
        }
        std::fprintf(stderr,"GST: %u/%u refined solar pages, %u virtual resolution, %.2f MiB fine depth\n",
            t.stats.shadow_pages,t.stats.shadow_candidates,fine,double(t.shadow_fine.size()*sizeof(float))/1048576.);
        // Original visibility is mandatory for the continuous solver. The
        // old coarse projection source is deliberately not substituted.
        t.stats.visibility_available=build_visibility(t.visibility,t.lo,t.cell,
            size_t(config.visibility_budget_mib)*1048576u);
        t.stats.visibility_triangles=t.visibility.triangles.size();
        t.stats.visibility_bytes=t.visibility.bytes();
        if(!t.stats.visibility_available)throw std::runtime_error("GST P1 requires original model visibility within budget");
        t.build_solar_cache();
        const double eps=std::max(t.cell*1.e-5,1.e-7),limit=std::sqrt(dot(t.hi-t.lo,t.hi-t.lo))+t.cell*2.;
        // The source is the same four solar directions and original geometry
        // as the display/reference visibility. Integrate over deterministic
        // samples drawn from each nodal mass; no coarse sun projection.
        std::atomic<uint32_t> next_node{0};
        std::atomic<uint64_t> solar_rays{0};
        auto inject=[&]{
            uint64_t rays=0;
            for(;;){
                uint32_t first=next_node.fetch_add(128u);
                if(first>=t.patches.size())break;
                for(uint32_t i=first;i<std::min<size_t>(size_t(first)+128u,t.patches.size());++i){
                    auto &p=t.patches[i];
                    double sun=0.;
                    for(uint32_t sample=0;sample<3u;++sample){
                        V normal=p.point_normals[sample];
                        V origin=p.points[sample]+normal*(eps*3.);
                        for(const auto &solar:t.solar_projections){
                            double cosine=dot(normal,solar.d);
                            if(cosine<=0.)continue;
                            ++rays;
                            if(!t.visibility.trace_cpu(origin,solar.d,limit,eps*.1,true).hit)
                                sun+=cosine/(12.*pi);
                        }
                    }
                    p.sun=p.area*sun;
                }
            }
            solar_rays.fetch_add(rays);
        };
        std::vector<std::thread> threads;
        for(uint32_t i=1;i<std::clamp(std::thread::hardware_concurrency(),1u,8u);++i)threads.emplace_back(inject);
        inject();for(auto &thread:threads)thread.join();
        t.stats.solar_quadrature_rays=solar_rays.load();
        std::fprintf(stderr,"GST: exact-geometry solar source, %llu quadrature rays\n",
            (unsigned long long)t.stats.solar_quadrature_rays);
        // Adaptive receiver-domain exchange refinement. Exact original
        // first-hit geometry supplies source nodal weights. Replace old
        // incident edges rather than adding duplicate energy.
        std::vector<uint32_t> candidates;
        for(uint32_t i=0;i<t.patches.size();++i){
            const auto &p=t.patches[i];
            double error=std::abs(projected_mass[i]-p.area)/p.area;
            t.stats.projected_area+=projected_mass[i];
            if(error>.18)candidates.push_back(i);
            t.quality[i]=float(std::clamp(1.-projected_mass[i]/p.area,0.,1.));
        }
        auto priority=[&](uint32_t i){
            double ratio=projected_mass[i]/t.patches[i].area;
            return ratio<=1.e-8?4.:std::min(3.,std::abs(ratio-1.));
        };
        std::sort(candidates.begin(),candidates.end(),[&](uint32_t a,uint32_t b){
            double x=priority(a),y=priority(b);
            return x==y?(t.patches[a].area==t.patches[b].area?a<b:t.patches[a].area>t.patches[b].area):x>y;
        });
        // Three origins, up to 12+27 directions per origin. Fixed global
        // ray budget bounds construction independent of scene complexity.
        const uint32_t refined=std::min(uint32_t(candidates.size()),config.refinement_ray_budget/117u);
        t.stats.refinement_skipped=candidates.size()-refined;
        std::vector<uint8_t> selected(t.patches.size(),0);
        for(uint32_t i=0;i<refined;++i)selected[candidates[i]]=1;
        for(auto it=edges.begin();it!=edges.end();){
            if(selected[uint32_t(it->first>>32)]||selected[uint32_t(it->first)])it=edges.erase(it);
            else ++it;
        }
        const std::array<double,2> x2{-1./std::sqrt(3.),1./std::sqrt(3.)};
        const std::array<double,3> x3{-std::sqrt(3./5.),0.,std::sqrt(3./5.)};
        const std::array<double,3> w3{5./9.,8./9.,5./9.};
        struct RefinedRow{std::vector<std::pair<uint32_t,double>> weights;double missing=0.;uint64_t rays=0,unmapped=0;};
        std::vector<RefinedRow> rows(refined);
        next_node.store(0);
        auto refine=[&]{
            for(;;){
                uint32_t index=next_node.fetch_add(1u);
                if(index>=refined)break;
                uint32_t i=candidates[index];
                const auto &p=t.patches[i];
                auto &row=rows[index];
                for(uint32_t sample=0;sample<3u;++sample){
                    V n=p.point_normals[sample],origin=p.points[sample]+n*(eps*3.);
                    std::vector<std::pair<uint32_t,double>> hits;
                    double missing=0.;
                    auto integrate=[&](uint32_t order){
                        hits.clear();missing=0.;double total=0.;
                        uint32_t first_domain=invalid;bool first=true,discontinuity=false;
                        double near_hit=limit;
                        for(uint32_t chart=0;chart<3u;++chart)
                        for(uint32_t a=0;a<order;++a)for(uint32_t b=0;b<order;++b){
                            double x=order==2u?x2[a]:x3[a],y=order==2u?x2[b]:x3[b];
                            double wa=order==2u?1.:w3[a],wb=order==2u?1.:w3[b];
                            V d=chart==0?V{1.,x,y}:chart==1?V{x,1.,y}:V{x,y,1.};
                            double l2=dot(d,d);d=unit(d);
                            double cosine=dot(d,n);
                            if(cosine<0.){d=d*(-1.);cosine=-cosine;}
                            double w=wa*wb*cosine/(pi*l2*std::sqrt(l2));
                            if(w<=1.e-12)continue;
                            total+=w;++row.rays;
                            auto hit=t.visibility.trace_cpu(origin,d,limit,eps*.1);
                            uint32_t domain=hit.hit?hit.material:invalid;
                            if(first){first=false;first_domain=domain;}
                            else if(domain!=first_domain)discontinuity=true;
                            if(!hit.hit)continue;
                            near_hit=std::min(near_hit,hit.distance);
                            V q=origin+d*hit.distance+t.lo;
                            auto basis=t.basis(q,hit.normal,hit.material);
                            for(uint32_t k=0;k<3u;++k){
                                double weight=w*basis.weight[k];
                                if(weight<=1.e-12)continue;
                                uint32_t target=existing(basis.key[k],hit.material);
                                if(target==invalid){missing+=weight;++row.unmapped;}
                                else hits.emplace_back(target,weight);
                            }
                        }
                        return std::pair{total,discontinuity||near_hit<t.cell*2.};
                    };
                    auto [total,difficult]=integrate(2u);
                    if(difficult)total=integrate(3u).first;
                    if(total<=1.e-30){row.missing+=1./3.;continue;}
                    row.missing+=missing/(3.*total);
                    for(auto [j,w]:hits)row.weights.emplace_back(j,p.area*w/(3.*total));
                }
            }
        };
        threads.clear();
        for(uint32_t i=1;i<std::clamp(std::thread::hardware_concurrency(),1u,8u);++i)threads.emplace_back(refine);
        refine();for(auto &thread:threads)thread.join();
        for(uint32_t index=0;index<refined;++index){
            uint32_t i=candidates[index];auto &row=rows[index];
            t.quality[i]=float(std::clamp(row.missing,0.,1.));
            t.stats.refinement_rays+=row.rays;t.stats.refinement_unmapped+=row.unmapped;
            for(auto [j,w]:row.weights){
                // Both refined directions represent the same reciprocal pair.
                if(selected[j])w*=.5;
                exchange(i,j,w);
            }
            ++t.stats.integrated_seeds;
        }
        std::vector<RefinedRow>().swap(rows);
        std::vector<double>().swap(projected_mass);
        for(float q:t.quality)if(q>.01f)++t.stats.unresolved_seeds;
        std::fprintf(stderr,"GST: %llu adaptively refined nodes, %llu deferred, %llu geometric rays, %llu unresolved nodes\n",
            (unsigned long long)t.stats.integrated_seeds,(unsigned long long)t.stats.refinement_skipped,
            (unsigned long long)t.stats.refinement_rays,(unsigned long long)t.stats.unresolved_seeds);
        // Enforce the row bound without destroying reciprocity. Scaling one
        // undirected exchange by min(endpoint factors) bounds both rows.
        // This is a conservative correction, not an exact integration proof.
        std::vector<double> row_mass(t.patches.size(),0.);
        for(auto [k,w]:edges){
            uint32_t a=uint32_t(k>>32),b=uint32_t(k);
            row_mass[a]+=w;if(a!=b)row_mass[b]+=w;
        }
        for(uint32_t i=0;i<row_mass.size();++i){
            if(row_mass[i]>t.patches[i].area&&row_mass[i]>0.){
                row_mass[i]=t.patches[i].area/row_mass[i];++t.stats.scaled_rows;
                t.quality[i]=std::max(t.quality[i],float(1.-row_mass[i]));
            }else row_mass[i]=1.;
        }
        for(auto &[k,w]:edges)w*=std::min(row_mass[uint32_t(k>>32)],row_mass[uint32_t(k)]);
        std::vector<double>().swap(row_mass);
        t.stats.unresolved_seeds=0;for(float q:t.quality)if(q>.01f)++t.stats.unresolved_seeds;
        const uint32_t n=uint32_t(t.patches.size());
        t.row.assign(size_t(n)+1,0);
        std::vector<std::pair<uint64_t,double>> sorted(edges.begin(),edges.end());
        std::unordered_map<uint64_t,double>().swap(edges);
        std::unordered_map<uint64_t,uint32_t>().swap(ids);
        t.compress_far(sorted);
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
            double sun=std::clamp(p.sun/std::max(p.area,1.e-30),0.,1./pi);
            double sum=0.;for(uint32_t j=t.row[i];j<t.row[i+1];++j)sum+=t.value[j];
            for(uint32_t j=t.incident_row[i];j<t.incident_row[i+1];++j)sum+=t.incident_weights[j];
            t.stats.max_row=std::max(t.stats.max_row,sum);
            if(sum>1.00001)throw std::runtime_error("GST nonconservative footprint row");
            t.injection.push_back(float(sun));
        }
        for(const auto &m:t.materials){t.source_rho.push_back(m.rho);t.source_emission.push_back(m.emission);}
        // Exact chart-local nodal key. Three direct hash lookups per receiver,
        // with no cross-chart or wide spatial recovery.
        uint32_t size=1;while(size<n*2u)size*=2u;
        t.table.assign(size,make_uint4(0u));
        for(uint32_t i=0;i<n;++i){
            const auto &p=t.patches[i];
            uint32_t j=hash(p.key,p.material)&(size-1),probes=1;
            while(t.table[j].z){j=(j+1)&(size-1);++probes;}
            t.stats.max_probe=std::max(t.stats.max_probe,probes+1u);
            t.table[j]=make_uint4(p.key,p.material,i+1u,1u);
        }
        t.stats.patches=n;t.stats.coefficients=t.row.back();
        // Keep the visibility accelerator within a separately reported budget.
        // If a scene exceeds it, the old projected visibility remains explicit;
        // never advertise exact visibility when the original model is absent.
        std::vector<std::pair<uint64_t,double>>().swap(sorted);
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
    lcompute::Device &gpu_;lcompute::Stream &stream_;
    uint32_t n_,native_,mask_,cells_,materials_,shadow_size_,max_probe_,solar_tiles_,solar_subdivision_;
    float4 lo_,shadow_center_,shadow_u_,shadow_v_,shadow_d_,shadow_rect_;
    float shadow_bias_,epsilon_,trace_distance_;
    uint32_t node_count_=0;
    bool exact_visibility_=false;
    size_t bytes_=0;
    lcompute::Buffer<uint4> table_;
    lcompute::Buffer<uint32_t> row_,col_,block_row_,block_nodes_,incident_row_,incident_side_;
    lcompute::Buffer<float> block_weights_,incident_weights_;
    lcompute::Buffer<float4> block_means_;
    lcompute::Buffer<float> value_,shadow_,shadow_fine_;
    lcompute::Buffer<uint32_t> shadow_pages_,solar_indices_;
    lcompute::Buffer<uint4> solar_beams_;
    lcompute::Buffer<float4> solar_params_;
    lcompute::Buffer<float4> visibility_nodes_,visibility_vertices_;
    lcompute::Buffer<uint4> visibility_triangles_;
    lcompute::Buffer<float> injection_,residual_;
    lcompute::Buffer<float4> rho_,emission_,source_rho_,source_emission_,b_[2],response_[2],basis_meta_;
    lcompute::Buffer<float> node_quality_;
    template<class T> lcompute::Buffer<T> upload(const std::vector<T> &src){
        auto b=gpu_.create_buffer<T>(std::max<size_t>(1,src.size()));
        bytes_+=std::max<size_t>(1,src.size())*sizeof(T);
        if(!src.empty())stream_<<b.copy_from(src.data())<<lcompute::synchronize();
        return b;
    }
    template<class T> lcompute::Buffer<T> alloc(size_t n){
        bytes_+=n*sizeof(T);return gpu_.create_buffer<T>(n);
    }
    template<class T> void release(lcompute::Buffer<T> &b){
        bytes_-=b.size()*sizeof(T);b=lcompute::Buffer<T>{};
    }
    lcompute::Float4 source(lcompute::UInt i,lcompute::UInt mode) const {
        using namespace lcompute;
        Float4 s=rho_->read(i)*injection_->read(i);
        if_(mode==1u,[&]{s=emission_->read(i);});
        return s;
    }
public:
    Stats stats;
    Gpu(lcompute::Device &gpu,lcompute::Stream &stream,const Transport &t)
        :gpu_(gpu),stream_(stream),n_(t.stats.patches),native_(t.stats.native_patches),mask_(uint32_t(t.table.size()-1)),
         cells_(t.cfg.cells),materials_(uint32_t(t.source_rho.size())),shadow_size_(t.cfg.shadow),max_probe_(t.stats.max_probe),solar_tiles_(t.cfg.solar_tiles),solar_subdivision_(t.cfg.solar_subdivision),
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
        using namespace lcompute;
        table_=upload(t.table);row_=upload(t.row);col_=upload(t.col);value_=upload(t.value);
        basis_meta_=upload(t.basis_meta);node_quality_=upload(t.quality);
        block_row_=upload(t.block_row);block_nodes_=upload(t.block_nodes);block_weights_=upload(t.block_weights);
        incident_row_=upload(t.incident_row);incident_side_=upload(t.incident_side);incident_weights_=upload(t.incident_weights);
        const uint32_t sides=uint32_t(t.block_row.size()-1u);
        block_means_=alloc<float4>(std::max(1u,sides));
        injection_=upload(t.injection);rho_=upload(t.rho);emission_=upload(t.emission);
        source_rho_=upload(t.source_rho);source_emission_=upload(t.source_emission);shadow_=upload(t.shadow_depth);
        shadow_fine_=upload(t.shadow_fine);shadow_pages_=upload(t.shadow_pages);
        solar_beams_=upload(t.solar_beams);solar_indices_=upload(t.solar_indices);
        std::vector<float4> solar_params;
        for(const auto &p:t.solar_projections){
            solar_params.push_back(vec4(p.u));solar_params.push_back(vec4(p.v));solar_params.push_back(vec4(p.d));
            solar_params.push_back(make_float4(float(p.x0),float(p.y0),float(1./p.dx),float(1./p.dy)));
        }
        solar_params_=upload(solar_params);
        
        if(exact_visibility_){
            visibility_nodes_=upload(t.visibility.nodes);
            visibility_vertices_=upload(t.visibility.vertices);
            visibility_triangles_=upload(t.visibility.triangles);
        }
        for(auto &b:b_)b=alloc<float4>(n_);
        for(auto &b:response_)b=alloc<float4>(n_);
        // The P0 nonnegative basis has diagonal area mass. For fixed reflectance
        // transport is linear, so independently solve unit sun and imported
        // emission responses once, then combine them in the image shader.
        auto prepare=gpu_.compile<1>([&](UInt mode){
            UInt i=dispatch_id().x;b_[0]->write(i,source(i,mode));
        });
        std::array<Shader1D<uint32_t>,2> step;
        std::array<Shader1D<>,2> reduce;
        for(uint32_t a=0;a<2;++a){
            uint32_t c=1-a;
            if(sides)reduce[a]=gpu_.compile<1>([&,a](){
                UInt i=dispatch_id().x;Float4 sum=lcompute::make_float4(0.f);
                for(auto j:lcompute::dynamic_range(block_row_->read(i),block_row_->read(i+1u)))
                    sum+=b_[a]->read(block_nodes_->read(j))*block_weights_->read(j);
                block_means_->write(i,sum);
            });
            step[a]=gpu_.compile<1>([&,a,c](UInt mode){
                UInt i=dispatch_id().x;Float4 sum=lcompute::make_float4(0.f);
                for(auto j:lcompute::dynamic_range(row_->read(i),row_->read(i+1u)))
                    sum+=b_[a]->read(col_->read(j))*value_->read(j);
                if(sides)for(auto j:lcompute::dynamic_range(incident_row_->read(i),incident_row_->read(i+1u)))
                    sum+=block_means_->read(incident_side_->read(j))*incident_weights_->read(j);
                b_[c]->write(i,source(i,mode)+rho_->read(i)*sum);
            });
        }
        auto finish=gpu_.compile<1>([&](UInt mode,UInt parity){
            UInt i=dispatch_id().x;Float4 b=b_[0]->read(i);
            if_(parity!=0u,[&]{b=b_[1]->read(i);});
            Float4 r=max(b-source(i,mode),lcompute::make_float4(0.f));
            if_(mode==0u,[&]{response_[0]->write(i,r);});
            if_(mode==1u,[&]{response_[1]->write(i,r);});

        });
        // Determine the required bounce count using the residual of the
        // actual discrete operator; then execute and verify that GPU solve.
        std::vector<float> local_residual(n_,0.f);
        for(uint32_t mode=0;mode<2;++mode){
            std::vector<float4> d(n_),b(n_),next(n_),actual(n_),means(sides);
            for(uint32_t i=0;i<n_;++i){
                d[i]=mode==1?t.emission[i]:t.rho[i]*t.injection[i];
                b[i]=d[i];
            }
            uint32_t iterations=0;
            double residual=0.;
            for(uint32_t k=0;k<=t.cfg.max_iterations;++k){
                double diff=0.,scale=0.;
                for(uint32_t i=0;i<sides;++i){
                    auto sum=luisa::make_float4(0.f);
                    for(uint32_t j=t.block_row[i];j<t.block_row[i+1u];++j)
                        sum+=b[t.block_nodes[j]]*t.block_weights[j];
                    means[i]=sum;
                }
                for(uint32_t i=0;i<n_;++i){
                    auto sum=luisa::make_float4(0.f);
                    for(uint32_t j=t.row[i];j<t.row[i+1];++j)sum+=b[t.col[j]]*t.value[j];
                    for(uint32_t j=t.incident_row[i];j<t.incident_row[i+1u];++j)
                        sum+=means[t.incident_side[j]]*t.incident_weights[j];
                    next[i]=d[i]+t.rho[i]*sum;
                    for(uint32_t c=0;c<3u;++c){
                        double delta=double(next[i][c])-b[i][c];
                        diff+=delta*delta;scale+=double(next[i][c])*next[i][c];
                    }
                }
                residual=std::sqrt(diff/std::max(scale,1.e-20));
                if(residual<=t.cfg.residual_tolerance||k==t.cfg.max_iterations)break;
                b.swap(next);++iterations;
            }
            for(uint32_t i=0;i<n_;++i){
                double e=0.,scale=0.;
                for(uint32_t c=0;c<3u;++c){
                    double x=double(next[i][c])-b[i][c];e+=x*x;
                    scale+=double(next[i][c])*next[i][c];
                }
                local_residual[i]=std::max(local_residual[i],float(std::sqrt(e/std::max(scale,1.e-12))));
            }
            stats.iterations[mode]=iterations;stats.residual[mode]=residual;
            std::fprintf(stderr,"GST: response %u, %u iterations, residual %.8g%s\n",
                mode,iterations,residual,residual>t.cfg.residual_tolerance?" (cap reached)":"");
            stream_<<prepare(mode).dispatch(n_);
            for(uint32_t j=0;j<iterations;++j){
                if(sides)stream_<<reduce[j%2]().dispatch(sides);
                stream_<<step[j%2](mode).dispatch(n_);
            }
            stream_<<finish(mode,iterations%2).dispatch(n_)<<lcompute::synchronize();
            stream_<<response_[mode].copy_to(actual.data())<<lcompute::synchronize();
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
        for(uint32_t i=native_;i<n_;++i)local_residual[i]=1.f;
        residual_=upload(local_residual);
        // Fixed geometry and material reflectance: two independent fields.
        // Destroy construction-only shaders and buffers after synchronization.
        prepare=Shader1D<uint32_t>{};
        finish=Shader1D<uint32_t,uint32_t>{};
        for(auto &s:step)s=Shader1D<uint32_t>{};
        for(auto &s:reduce)s=Shader1D<>{};
        release(row_);release(col_);release(value_);release(rho_);release(emission_);
        release(block_row_);release(block_nodes_);release(block_weights_);release(incident_row_);
        release(incident_side_);release(incident_weights_);release(block_means_);
        for(auto &b:b_)release(b);
        // Every basis node participated in the same transport solve. No
        // post-solve neighbor gather or repaired radiance buffer is used.
        std::fprintf(stderr,"GST: %u native basis nodes, %llu nodes with quadrature deficit\n",
            native_,(unsigned long long)stats.unresolved_seeds);
    }
    size_t device_bytes() const{return bytes_;}
    bool exact_visibility()const{return exact_visibility_;}
    struct VisibilityHit { lcompute::Float t;lcompute::Float3 normal;lcompute::UInt material;lcompute::Bool hit; };
    // Trace an exact triangle visibility segment through the original model.
    // The returned normal faces the ray origin. All arithmetic is scene-local.
    VisibilityHit trace(lcompute::Float3 origin,lcompute::Float3 direction,lcompute::Float limit,
                        lcompute::UInt domain,lcompute::Float3 normal_filter,bool filter,bool any_hit=false) const {
        using namespace lcompute;
        Float nearest=limit;
        Float3 hit_normal=lcompute::make_float3(0.f);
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
            for(auto iteration:lcompute::dynamic_range(node_count_)){
                if_(index>=node_count_,[&]{break_();});
                if(any_hit)if_(found,[&]{break_();});
                Float4 low=visibility_nodes_->read(index*2u);
                Float4 high=visibility_nodes_->read(index*2u+1u);
                Float3 l=(low.xyz()-origin)*inv,h=(high.xyz()-origin)*inv;
                Float3 mn=min(l,h),mx=max(l,h);
                Float t_near=max(max(mn.x,mn.y),max(mn.z,epsilon_*.1f));
                Float t_far=min(min(mx.x,mx.y),min(mx.z,nearest));
                if_(t_near<=t_far,[&]{
                    if_(low.w<0.f,[&]{
                        UInt first=cast<uint32_t>(-low.w)-1u;
                        UInt count=cast<uint32_t>(high.w);
                        for(auto k:lcompute::dynamic_range(count)){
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
    struct Receiver { lcompute::Float3 position,normal;lcompute::Bool mapped; };
    Receiver receiver(lcompute::Float3 p,lcompute::Float3 n,lcompute::UInt domain) const {
        using namespace lcompute;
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
            // Normal-line projection misses at simplified edges and small
            // ornaments. Recover the closest original triangle point instead.
            // Keep the search on the same source domain and near its plane.
            if_(!mapped,[&]{
                Float best2=reach*reach*.25f;
                UInt index=0u;
                for(auto iteration:lcompute::dynamic_range(node_count_)){
                    if_(index>=node_count_,[&]{break_();});
                    Float4 low=visibility_nodes_->read(index*2u),high=visibility_nodes_->read(index*2u+1u);
                    Float3 delta=max(max(low.xyz()-local,local-high.xyz()),lcompute::make_float3(0.f));
                    if_(dot(delta,delta)<best2,[&]{
                        if_(low.w<0.f,[&]{
                            UInt first=cast<uint32_t>(-low.w)-1u,count=cast<uint32_t>(high.w);
                            for(auto k:lcompute::dynamic_range(count)){
                                UInt4 tri=visibility_triangles_->read(first+k);
                                if_(tri.w==domain,[&]{
                                    Float3 a=visibility_vertices_->read(tri.x).xyz();
                                    Float3 b=visibility_vertices_->read(tri.y).xyz();
                                    Float3 c=visibility_vertices_->read(tri.z).xyz();
                                    Float3 ab=b-a,ac=c-a,nn=cross(ab,ac);
                                    Float area2=dot(nn,nn);
                                    if_(area2>1.e-30f,[&]{
                                        Float3 pn=nn/sqrt(area2);
                                        if_(dot(pn,n)<0.f,[&]{pn=-pn;});
                                        if_(dot(pn,n)>.8f,[&]{
                                            Float3 q=local-pn*dot(local-a,pn);
                                            Float u=dot(cross(q-a,ac),nn)/area2;
                                            Float v=dot(cross(ab,q-a),nn)/area2;
                                            auto accept=[&](Float3 point){
                                                Float3 diff=point-local;
                                                Float dist=dot(diff,diff);
                                                if_(dist<best2,[&]{
                                                    best2=dist;position=point+origin.xyz();normal=pn;mapped=true;
                                                });
                                            };
                                            if_((u>=0.f)&(v>=0.f)&(u+v<=1.f),[&]{accept(q);})
                                            .else_([&]{
                                                auto edge=[&](Float3 x,Float3 y){
                                                    Float3 e=y-x;
                                                    accept(x+e*clamp(dot(local-x,e)/max(dot(e,e),1.e-30f),0.f,1.f));
                                                };
                                                edge(a,b);edge(b,c);edge(c,a);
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
            });
            if_(dot(normal,n)<0.f,[&]{normal=-normal;});
        }
        return {position,normal,mapped};
    }
    lcompute::UInt4 lookup_cell(lcompute::UInt key,lcompute::UInt material) const {
        using namespace lcompute;
        UInt h=key^(material*0x9e3779b9u);h^=h>>16u;h*=0x7feb352du;
        h^=h>>15u;h*=0x846ca68bu;h^=h>>16u;
        UInt4 result=lcompute::make_uint4(0u);
        for(auto k:lcompute::dynamic_range(max_probe_)){
            UInt4 e=table_->read((h+k)&mask_);
            if_(e.z==0u,[&]{break_();});
            if_((e.x==key)&(e.y==material),[&]{result=e;break_();});
        }
        return result;
    }
    struct Sample {
        lcompute::Float3 indirect,solar,emissive;
        lcompute::Float weight,unresolved,residual;
        lcompute::Bool gathered,repaired;
    };
    struct Responses { lcompute::Float3 solar,emissive; };
    Responses radiance(lcompute::UInt patch,lcompute::UInt material,bool outgoing) const {
        using namespace lcompute;
        Float3 solar=response_[0]->read(patch).xyz(),emissive=response_[1]->read(patch).xyz();
        if(outgoing){
            solar+=material_rho(material)*injection_->read(patch);
            emissive+=material_emission(material);
        }
        return {solar,emissive};
    }
    Sample sample_nodal(lcompute::Float3 p,lcompute::Float3 n,lcompute::UInt domain,
                        lcompute::Float3 sun,bool read_residual=false) const {
        using namespace lcompute;
        Float3 solar=lcompute::make_float3(0.f),emissive=lcompute::make_float3(0.f);
        Float total=0.f,missing=0.f,res=0.f;
        if_(domain<materials_-1u,[&]{
            Float4 grid=basis_meta_->read(domain*2u),orientation=basis_meta_->read(domain*2u+1u);
            Float4 origin=lo_;
            Float3 q=(p-origin.xyz()-grid.xyz())*grid.w;
            Float x=q.y,y=q.z;
            if_(orientation.w==1.f,[&]{x=q.z;y=q.x;});
            if_(orientation.w==2.f,[&]{x=q.x;y=q.y;});
            // Only a tiny numerical margin is accepted at a chart boundary.
            if_((x>=-.01f)&(y>=-.01f)&(x<16383.f)&(y<16383.f),[&]{
                x=max(x,0.f);y=max(y,0.f);
                Float fx=floor(x),fy=floor(y),u=x-fx,v=y-fy;
                UInt ix=cast<uint32_t>(fx),iy=cast<uint32_t>(fy);
                UInt side=0u;if_(dot(n,orientation.xyz())<0.f,[&]{side=1u<<28u;});
                UInt k0=ix|(iy<<14u)|side;
                UInt k1=(ix+1u)|(iy<<14u)|side;
                UInt k2=(ix+1u)|((iy+1u)<<14u)|side;
                Float w0=1.f-u,w1=u-v,w2=v;
                if_(v>u,[&]{
                    k1=ix|((iy+1u)<<14u)|side;w0=1.f-v;w1=v-u;w2=u;
                });
                auto add=[&](UInt key,Float w){
                    if_(w>1.e-7f,[&]{
                        UInt4 entry=lookup_cell(key,domain);
                        if_(entry.z!=0u,[&]{
                            UInt patch=entry.z-1u;
                            solar+=response_[0]->read(patch).xyz()*w;
                            emissive+=response_[1]->read(patch).xyz()*w;
                            missing+=node_quality_->read(patch)*w;
                            if(read_residual)res+=residual_->read(patch)*w;
                            total+=w;
                        }).else_([&]{missing+=w;});
                    });
                };
                add(k0,w0);add(k1,w1);add(k2,w2);
                // Missing basis mass is not invented by sampling a different
                // surface. Renormalize only the same chart's available nodes.
                if_(total>1.e-7f,[&]{solar/=total;emissive/=total;res/=total;});
            });
        });
        return {solar*sun+emissive,solar,emissive,total,clamp(missing,0.f,1.f),res,
                Bool(false),total<.99999f};
    }
    Sample sample(lcompute::Float3 p,lcompute::Float3 n,lcompute::UInt material,lcompute::Float3 sun) const {
        return sample_nodal(p,n,material,sun);
    }
    Sample sample_realtime(lcompute::Float3 p,lcompute::Float3 n,lcompute::UInt material,
                           lcompute::Float3 sun,bool read_residual=false) const {
        return sample_nodal(p,n,material,sun,read_residual);
    }
    // Independent diffuse path tracer. No GST coefficients, interpolation,
    // receiver mapping, or Nanite visibility are consulted.
    static lcompute::UInt random_bits(lcompute::UInt x) {
        x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;x^=x>>16u;
        return x;
    }
    static lcompute::Float random(lcompute::UInt &state) {
        using namespace lcompute;
        state=state*747796405u+2891336453u;
        return cast<float>(random_bits(state)>>8u)*(1.f/16777216.f);
    }
    struct ReferenceSample { lcompute::Float3 direct,indirect; };
    struct Primary { lcompute::Float3 position,normal; lcompute::Float distance; lcompute::UInt domain; lcompute::Bool hit; };
    Primary primary(lcompute::Float3 eye,lcompute::Float3 direction) const {
        using namespace lcompute;
        Float4 origin=lo_;
        Float3 d=normalize(direction);
        auto h=trace(eye-origin.xyz(),d,1.e30f,0u,lcompute::make_float3(0.f),false);
        Float3 point=eye;
        if_(h.hit,[&]{point=eye+d*h.t;});
        return {point,h.normal,h.t,h.material,h.hit};
    }
    ReferenceSample reference_components(lcompute::Float3 eye,lcompute::Float3 direction,lcompute::Float3 sun,
                              lcompute::UInt seed,lcompute::UInt max_bounces,lcompute::Bool compute_direct=true) const {
        using namespace lcompute;
        Float3 direct_radiance=lcompute::make_float3(0.f),indirect_radiance=lcompute::make_float3(0.f);
        if(exact_visibility_){
            Float4 origin=lo_,sd=shadow_d_,su=shadow_u_,sv=shadow_v_;
            Float3 o=eye-origin.xyz(),d=normalize(direction);
            Float3 throughput=lcompute::make_float3(1.f);
            for(auto bounce:lcompute::dynamic_range(max_bounces)){
                auto hit=trace(o,d,1.e30f,0u,lcompute::make_float3(0.f),false);
                if_(!hit.hit,[&]{break_();});
                Float3 n=hit.normal,p=o+d*hit.t;
                Float3 rho=material_rho(hit.material);
                Float3 contribution=throughput*material_emission(hit.material);
                if_(bounce==0u,[&]{
                    if_(compute_direct,[&]{
                        direct_radiance=material_emission(hit.material)+direct(p+origin.xyz(),n,n,hit.material,sun,false);
                    });
                }).else_([&]{
                // One uniformly chosen sample from the same four solar
                // directions as GST; unbiased for that discrete light model.
                UInt light=cast<uint32_t>(random(seed)*4.f);
                Float sx=-1.f,sy=-1.f;
                if_((light&1u)!=0u,[&]{sx=1.f;});
                if_((light&2u)!=0u,[&]{sy=1.f;});
                Float3 wi=solar_params_->read(light*4u+2u).xyz();
                Float cosine=dot(n,wi);
                if_(cosine>0.f,[&]{
                    auto blocker=trace(p+n*(epsilon_*3.f),wi,trace_distance_,
                        0u,lcompute::make_float3(0.f),false,true);
                    if_(!blocker.hit,[&]{contribution+=throughput*rho*sun*(cosine*float(1./pi));});
                });
                indirect_radiance+=contribution;
                });
                throughput*=rho;
                if_(max(throughput.x,max(throughput.y,throughput.z))<=0.f,[&]{break_();});
                if_(bounce>=3u,[&]{
                    Float survival=clamp(max(throughput.x,max(throughput.y,throughput.z)),.05f,.95f);
                    if_(random(seed)>=survival,[&]{break_();});
                    throughput/=survival;
                });
                // Cosine-weighted Lambertian sampling cancels BRDF*cos/pdf.
                Float r2=random(seed),phi=2.f*float(pi)*random(seed);
                Float3 axis=lcompute::make_float3(0.f,1.f,0.f);
                if_(abs(n.y)>.9f,[&]{axis=lcompute::make_float3(1.f,0.f,0.f);});
                Float3 tangent=normalize(cross(axis,n)),bitangent=cross(n,tangent);
                Float r=sqrt(r2);
                d=normalize(tangent*(r*cos(phi))+bitangent*(r*sin(phi))+n*sqrt(max(0.f,1.f-r2)));
                o=p+n*(epsilon_*3.f);
            }
        }
        return {direct_radiance,indirect_radiance};
    }
    lcompute::Float3 reference_path(lcompute::Float3 eye,lcompute::Float3 direction,lcompute::Float3 sun,
                                    lcompute::UInt seed,lcompute::UInt max_bounces) const {
        auto r=reference_components(eye,direction,sun,seed,max_bounces);
        return r.direct+r.indirect;
    }
    lcompute::Float3 material_rho(lcompute::UInt m) const{return source_rho_->read(lcompute::min(m,materials_-1u)).xyz();}
    lcompute::Float3 material_emission(lcompute::UInt m) const{return source_emission_->read(lcompute::min(m,materials_-1u)).xyz();}
    struct SolarBeam { lcompute::Bool resolved,visible; };
    SolarBeam beam_visibility(lcompute::Float3 p,lcompute::Float3 n,lcompute::UInt k)const{
        using namespace lcompute;
        Bool resolved=false,visible=false;
        if(exact_visibility_){
            Float4 origin=lo_,center=shadow_center_;
            Float3 o=p-origin.xyz()+n*(epsilon_*3.f);
            Float3 q=o-(center.xyz()-origin.xyz());
            Float3 u=solar_params_->read(k*4u).xyz(),v=solar_params_->read(k*4u+1u).xyz();
            Float3 d=solar_params_->read(k*4u+2u).xyz();
            Float4 rect=solar_params_->read(k*4u+3u);
            Float x=(dot(q,u)-rect.x)*rect.z*float(solar_tiles_)/float(shadow_size_);
            Float y=(dot(q,v)-rect.y)*rect.w*float(solar_tiles_)/float(shadow_size_);
            Float z=dot(q,d);
            if_((x>=0.f)&(y>=0.f)&(x<float(solar_tiles_))&(y<float(solar_tiles_)),[&]{
                UInt index=k*solar_tiles_*solar_tiles_+cast<uint32_t>(y)*solar_tiles_+cast<uint32_t>(x);
                UInt4 e=solar_beams_->read(index);
                Float fx=x-floor(x),fy=y-floor(y);
                for(auto depth:lcompute::dynamic_range(solar_subdivision_)){
                    if_(e.w!=beam_branch,[&]{break_();});
                    // Descend only when neither conservative bound resolves
                    // the ray. The complete leaf remains strictly bounded.
                    if_((z>as<float>(e.y)+epsilon_)|(z+epsilon_<as<float>(e.x)),[&]{break_();});
                    fx*=2.f;fy*=2.f;
                    UInt cx=cast<uint32_t>(fx),cy=cast<uint32_t>(fy);
                    e=solar_beams_->read(e.z+cx+cy*2u);
                    fx-=cast<float>(cx);fy-=cast<float>(cy);
                }
                if_(z>as<float>(e.y)+epsilon_,[&]{resolved=true;visible=true;})
                .else_([&]{
                    if_(z+epsilon_<as<float>(e.x),[&]{resolved=true;visible=false;})
                    .else_([&]{
                        if_((e.w!=invalid)&(e.w!=beam_branch),[&]{
                            resolved=true;visible=true;
                            for(auto j:lcompute::dynamic_range(e.w)){
                                UInt4 tri=visibility_triangles_->read(solar_indices_->read(e.z+j));
                                Float3 a=visibility_vertices_->read(tri.x).xyz();
                                Float3 b=visibility_vertices_->read(tri.y).xyz();
                                Float3 c=visibility_vertices_->read(tri.z).xyz();
                                Float3 e1=b-a,e2=c-a,h=cross(d,e2);
                                Float determinant=dot(e1,h);
                                if_((abs(determinant)>1.e-20f)&(dot(cross(e1,e2),cross(e1,e2))>1.e-30f),[&]{
                                    Float inv=1.f/determinant;
                                    Float3 delta=o-a,r=cross(delta,e1);
                                    Float uu=dot(delta,h)*inv,vv=dot(d,r)*inv,distance=dot(e2,r)*inv;
                                    if_((uu>=-1.e-6f)&(vv>=-1.e-6f)&(uu+vv<=1.000001f)&
                                        (distance>epsilon_*.1f)&(distance<trace_distance_),[&]{visible=false;break_();});
                                });
                            }
                        });
                    });
                });
            });
        }
        return {resolved,visible};
    }
    lcompute::Float solar_cache_coverage(lcompute::Float3 p,lcompute::Float3 n) const {
        using namespace lcompute;
        Float covered=0.f;
        for(auto k:lcompute::dynamic_range(4u)){
            Float3 d=solar_params_->read(k*4u+2u).xyz();
            if_(dot(n,d)<=0.f,[&]{covered+=.25f;}).else_([&]{
                auto b=beam_visibility(p,n,k);
                if_(b.resolved,[&]{covered+=.25f;});
            });
        }
        return covered;
    }
    lcompute::Float solar_visibility(lcompute::Float3 p,lcompute::Float3 normal,lcompute::Float3 shading,bool cosine_weighted,bool realtime=false) const {
        using namespace lcompute;
        Float4 center=shadow_center_,u=shadow_u_,v=shadow_v_,d=shadow_d_,rect=shadow_rect_;
        if(exact_visibility_&&!realtime){
            Float vis=0.f;Float4 origin=lo_;
            // Four deterministic directions across the physical solar disk
            // (angular radius ~0.266 degrees), not a receiver-position blur.
            for(auto j:lcompute::dynamic_range(4u)){
                Float sx=-1.f,sy=-1.f;
                if_((j&1u)!=0u,[&]{sx=1.f;});if_((j&2u)!=0u,[&]{sy=1.f;});
                Float3 direction=solar_params_->read(j*4u+2u).xyz();
                if_(dot(normal,direction)>1.e-4f,[&]{
                    auto h=trace(p-origin.xyz()+normal*(epsilon_*3.f),direction,
                        trace_distance_,0u,lcompute::make_float3(0.f),false,true);
                    if_(!h.hit,[&]{
                        if(cosine_weighted)vis+=.25f*max(0.f,dot(shading,direction));
                        else vis+=.25f;
                    });
                });
            }
            return vis;
        }
        Float vis=0.f;
        const uint32_t tiles=shadow_size_/8u,fine_size=shadow_size_*8u;
        Float3 q=p-center.xyz();
        for(auto k:lcompute::dynamic_range(4u)){
            Float3 u=solar_params_->read(k*4u).xyz(),v=solar_params_->read(k*4u+1u).xyz();
            Float3 d=solar_params_->read(k*4u+2u).xyz();
            Float4 rect=solar_params_->read(k*4u+3u);
            Float x=(dot(q,u)-rect.x)*rect.z,y=(dot(q,v)-rect.y)*rect.w;
            Float depth=dot(q,d),cosine=dot(normal,d);
            if_((x>=0.f)&(y>=0.f)&(x<float(shadow_size_))&(y<float(shadow_size_))&(cosine>1.e-4f),[&]{
                auto beam=beam_visibility(p,normal,k);
                if_(beam.resolved,[&]{
                    if_(beam.visible,[&]{vis+=.25f*(cosine_weighted?max(0.f,dot(shading,d)):Float(1.f));});
                }).else_([&]{
                UInt tx=cast<uint32_t>(x)/8u,ty=cast<uint32_t>(y)/8u;
                UInt page=shadow_pages_->read(k*tiles*tiles+ty*tiles+tx);
                Float scale=1.f;
                if_(page!=invalid,[&]{scale=8.f;});
                Float fx=x*scale-.5f,fy=y*scale-.5f;
                Float lx=floor(fx),ly=floor(fy),fracx=fx-lx,fracy=fy-ly;
                Float shadow=0.f;
                for(auto j:lcompute::dynamic_range(4u)){
                    UInt bx=j&1u,by=j>>1u;
                    Float xx=clamp(lx+cast<float>(bx),0.f,float(shadow_size_)*scale-1.f);
                    Float yy=clamp(ly+cast<float>(by),0.f,float(shadow_size_)*scale-1.f);
                    UInt ix=cast<uint32_t>(xx),iy=cast<uint32_t>(yy);
                    Float z=0.f,samplex=(xx+.5f)/scale,sampley=(yy+.5f)/scale;
                    Float bias=shadow_bias_;
                    if_(page!=invalid,[&]{
                        UInt other=shadow_pages_->read(k*tiles*tiles+(iy/64u)*tiles+ix/64u);
                        if_(other!=invalid,[&]{
                            z=shadow_fine_->read(other*4096u+(iy%64u)*64u+ix%64u);
                            bias/=8.f;
                        }).else_([&]{
                            z=shadow_->read(k*shadow_size_*shadow_size_+(iy/8u)*shadow_size_+ix/8u);
                            samplex=cast<float>(ix/8u)+.5f;sampley=cast<float>(iy/8u)+.5f;
                        });
                    }).else_([&]{
                        z=shadow_->read(k*shadow_size_*shadow_size_+iy*shadow_size_+ix);
                    });
                    Float du=(x-samplex)/rect.z,dv=(y-sampley)/rect.w;
                    Float receiver=depth+(dot(normal,u)*du+dot(normal,v)*dv)/cosine;
                    Float wx=1.f-fracx,wy=1.f-fracy;
                    if_(bx!=0u,[&]{wx=fracx;});if_(by!=0u,[&]{wy=fracy;});
                    if_(receiver+bias>=z,[&]{shadow+=wx*wy;});
                }
                if(cosine_weighted)shadow*=max(0.f,dot(shading,d));
                vis+=shadow*.25f;
                });
            });
        }
        return vis;
    }
    lcompute::Float shadow_visibility(lcompute::Float3 p,lcompute::Float3 normal) const {
        return solar_visibility(p,normal,normal,false);
    }
    lcompute::Float3 direct(lcompute::Float3 p,lcompute::Float3 geometric_normal,lcompute::Float3 shading_normal,
                      lcompute::UInt material,lcompute::Float3 sun,bool realtime=false) const {
        using namespace lcompute;
        Float irradiance_factor=solar_visibility(p,geometric_normal,shading_normal,true,realtime);
        Float3 irradiance=sun*(irradiance_factor*float(1./pi));
        return material_rho(material)*irradiance;
    }
};
} // namespace gst
