#pragma once
// GST: bounded deterministic receiver-space diffuse transport.
// Original model geometry, deterministic visibility queries and static surface
// responses. No external transport files or temporal radiance history.
// Chart-local P1/P0 basis, row-conservative deterministic hemisphere integration.
// The sampled discrete operator is directed (not exactly reciprocal).
#include <luisa/luisa-compute.h>
#include <luisa/dsl/syntax.h>
#include <algorithm>
#include <bit>
#include <thread>
#include <mutex>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <queue>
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
constexpr uint32_t spatial_samples = 16u;
constexpr uint32_t group_bit=0x80000000u;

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
    uint32_t max_iterations=96;
    uint32_t refinement_ray_budget=48000000;
    double residual_tolerance=1.e-4;
    bool physical_correction=true,gradient_reconstruction=false,local_details=false,adaptive_rays=true,far_groups=true,statistical_fit=true;
    uint32_t correction_iterations=12u;
    uint32_t runtime_budget_mib=256u;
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
    double max_row=0.,mean_escape=0.,mean_missing=0.,mean_compression_l1=0.,max_row_closure=0.;
    uint64_t compressed_rows=0,correction_rays=0,correction_nodes=0,correction_solar_rays=0,pilot_rays=0;
    double mean_compression_radiance=0.;
    double physical_residual_rms=0.,physical_residual_se=0.,correction_rms=0.;
    bool gradients_active=false;
    uint64_t detail_rays=0,detail_shadow_rays=0,detail_cells=0,detail_candidates=0;
    double detail_rms=0.;
    std::array<double,2> source_fit_rms{},field_fit_rms{},source_noise_rms{};
    double source_holdout_raw_rms=0.,source_holdout_fit_rms=0.;
    uint64_t source_holdout_nodes=0,source_fit_rejected_charts=0;
    std::array<uint64_t,2> source_fit_nodes{},field_fit_nodes{};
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
// Compact actual-surface reservoir with octahedral normals.
struct SurfaceSite {
    float x=0.f,y=0.f,z=0.f;uint32_t normal_bits=0u;
    V position()const{return {x,y,z};}
    V normal()const{
        double a=double(normal_bits&65535u)/32767.5-1.,b=double(normal_bits>>16u)/32767.5-1.;
        double c=1.-std::abs(a)-std::abs(b);
        if(c<0.){
            double old=a;a=std::copysign(1.-std::abs(b),a);b=std::copysign(1.-std::abs(old),b);
        }
        return unit({a,b,c});
    }
    static SurfaceSite make(V p,V n){
        double scale=1./std::max(std::abs(n.x)+std::abs(n.y)+std::abs(n.z),1.e-30);
        double a=n.x*scale,b=n.y*scale;
        if(n.z<0.){
            double old=a;a=std::copysign(1.-std::abs(b),a);b=std::copysign(1.-std::abs(old),b);
        }
        auto encode=[](double v){return uint32_t(std::lround(std::clamp(v*.5+.5,0.,1.)*65535.));};
        return {float(p.x),float(p.y),float(p.z),encode(a)|(encode(b)<<16u)};
    }
};
static_assert(sizeof(SurfaceSite)==16u);
struct Patch {
    uint32_t key,material;
    double area=0.,geometry_area=0.;
    V position_sum{},normal_sum{},anchor{},anchor_normal{};
    double anchor_weight=0.;
    std::array<SurfaceSite,spatial_samples> points{};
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
        // Round outward even when the float ULP exceeds the requested pad.
        auto outward=[](double x,bool upper){
            return std::nextafter(float(x),upper?std::numeric_limits<float>::infinity():
                -std::numeric_limits<float>::infinity());
        };
        nodes[node*2u]=make_float4(outward(lo.x-pad,false),outward(lo.y-pad,false),outward(lo.z-pad,false),code);
        nodes[node*2u+1u]=make_float4(outward(hi.x+pad,true),outward(hi.y+pad,true),outward(hi.z+pad,true),end);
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
                    if(u< -1.e-6||u>1.+1.e-6)continue;
                    V r=cross(q,e1);double v=dot(d,r)/det;
                    if(v< -1.e-6||u+v>1.+1.e-6)continue;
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
    std::vector<float> quality;
    std::vector<uint32_t> integration_count;
    std::vector<float4> first_solar,first_emission;
    std::array<std::vector<float>,2> source_variance;
    std::vector<float> chart_fit_gain;
    std::vector<float4> basis_meta;
    std::vector<uint32_t> solar_indices;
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
        const double pad=std::max({cell*4.e-5, std::sqrt(dot(hi-lo,hi-lo))*4.e-6,1.e-7});
        solar_beams.assign(all,make_uint4(std::bit_cast<uint32_t>(empty),
            std::bit_cast<uint32_t>(empty),0u,invalid));
        const size_t table_bytes=all*sizeof(uint4),budget=size_t(cfg.solar_cache_mib)*1048576u;
        if(!stats.visibility_available||table_bytes>=budget){solar_beams.clear();return;}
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
    // Construction-time statistical reconstruction in surface space.
    // The local affine model is a prior for uncertain estimates, not a
    // filter on the rendered image. Same-chart, same-side connected planar
    // support only; never bridge missing nodes or a geometric crease.
    struct FitReport {double rms=0.,noise=0.;uint64_t nodes=0;};
    FitReport fit_field(std::vector<float4> &field,const std::vector<float> &variance,
                        bool propagated,bool use_chart_gain=false) const {
        FitReport report{};
        const uint32_t n=uint32_t(patches.size());
        if(!cfg.statistical_fit||n==0)return report;
        std::vector<float4> out=field;
        auto lookup=[&](uint32_t key,uint32_t domain){
            uint32_t mask=uint32_t(table.size()-1u),h=hash(key,domain);
            for(uint32_t k=0;k<stats.max_probe;++k){
                auto e=table[(h+k)&mask];if(!e.z)break;
                if(e.x==key&&e.y==domain)return e.z-1u;
            }
            return invalid;
        };
        auto sq=[](const float4 &v){
            return (double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z)/3.;
        };
        auto noise=[&](uint32_t id){
            double v=std::max(0.,double(variance[id]));
            // The first-bounce variance alone misses uncertainty introduced
            // by later transport links. Use a conservative sample-count
            // proxy for the propagated field; it is not an exact variance.
            if(propagated)v+=sq(field[id])/std::max(1u,integration_count[id]);
            return v;
        };
        std::atomic<uint32_t> next{0};
        std::mutex total_mutex;
        double total_change=0.,total_noise=0.,total_area=0.;
        auto work=[&]{
            double change=0.,noise_mass=0.,area_mass=0.;uint64_t affected=0;
            for(;;){
                uint32_t start=next.fetch_add(64u);if(start>=n)break;
                for(uint32_t i=start;i<std::min(n,start+64u);++i){
                    const auto &p=patches[i];const auto &m=material(p.material);
                    double own_var=noise(i);
                    area_mass+=p.area;noise_mass+=p.area*own_var;
                    if(m.grid.w<=0.f)continue;
                    double chart_gain=use_chart_gain&&!chart_fit_gain.empty()?chart_fit_gain[p.material]:1.;
                    if(chart_gain<=0.)continue;
                    V center=p.position_sum*(1./p.area),normal=unit(p.normal_sum);
                    if(dot(normal,normal)<.5)continue;
                    uint32_t axis=uint32_t(m.orientation.w);
                    struct Site{uint32_t id;int x,y;double u,v,w,var;};
                    std::array<Site,25> sites{};
                    std::array<bool,25> visited{};
                    sites[0]={i,0,0,0.,0.,1.,own_var};visited[12]=true;
                    uint32_t count=1;
                    // Flood the 5x5 chart neighborhood along valid grid
                    // edges; no interpolation across missing surface support.
                    constexpr int dx[]={-1,1,0,0},dy[]={0,0,-1,1};
                    int ix=int(p.key&16383u),iy=int((p.key>>14u)&16383u);
                    uint32_t side=p.key&(1u<<28u);
                    for(uint32_t k=0;k<count;++k)for(uint32_t dir=0;dir<4u;++dir){
                        int x=sites[k].x+dx[dir],y=sites[k].y+dy[dir];
                        if(std::abs(x)+std::abs(y)>2)continue;
                        int slot=(y+2)*5+x+2;
                        if(visited[slot])continue;
                        visited[slot]=true;
                        if(ix+x<0||ix+x>16383||iy+y<0||iy+y>16383)continue;
                        uint32_t j=lookup(uint32_t(ix+x)|(uint32_t(iy+y)<<14u)|side,p.material);
                        if(j==invalid)continue;
                        const auto &q=patches[j];
                        V pos=q.position_sum*(1./q.area),nn=unit(q.normal_sum),d=pos-center;
                        if(dot(normal,nn)<.985||std::abs(dot(d,normal))*m.grid.w>.12||
                           dot(d,d)*m.grid.w*m.grid.w>12.)continue;
                        // Also require continuity between the current site
                        // and its immediate neighbor.
                        const auto &a=patches[sites[k].id];
                        V edge=pos-a.position_sum*(1./a.area);
                        if(dot(edge,edge)*m.grid.w*m.grid.w>4.)continue;
                        sites[count++]={j,x,y,component(d,(axis+1u)%3u)*m.grid.w,
                            component(d,(axis+2u)%3u)*m.grid.w,0.,noise(j)};
                    }
                    if(count<4u)continue;
                    double average_var=0.;
                    for(uint32_t k=0;k<count;++k)average_var+=sites[k].var;
                    average_var/=count;
                    // A zero-hit estimate is not necessarily a zero-noise
                    // estimate. Borrow a conservative variance floor only.
                    double floor=std::max(1.e-20,.25*average_var);
                    double sw=0.,su=0.,sv=0.;std::array<double,3> mean{};
                    for(uint32_t k=0;k<count;++k){
                        auto &a=sites[k];
                        a.w=1./((1.+.5*(a.u*a.u+a.v*a.v))*std::max(a.var,floor));
                        // Bound the weight ratio to avoid a single dark node
                        // dominating the fit.
                        a.w=std::min(a.w,4./std::max(average_var,1.e-20));
                        sw+=a.w;su+=a.w*a.u;sv+=a.w*a.v;
                        for(uint32_t c=0;c<3u;++c)mean[c]+=a.w*field[a.id][c];
                    }
                    su/=sw;sv/=sw;for(auto &v:mean)v/=sw;
                    double uu=0.,uv=0.,vv=0.;std::array<double,3> uy{},vy{};
                    for(uint32_t k=0;k<count;++k){
                        const auto &a=sites[k];double u=a.u-su,v=a.v-sv,w=a.w/sw;
                        uu+=w*u*u;uv+=w*u*v;vv+=w*v*v;
                        for(uint32_t c=0;c<3u;++c){
                            double f=field[a.id][c]-mean[c];uy[c]+=w*u*f;vy[c]+=w*v*f;
                        }
                    }
                    // If the local support is nearly one-dimensional,
                    // avoid inventing a transverse slope.
                    double ridge=1.e-8*std::max(1.,uu+vv);
                    uu+=ridge;vv+=ridge;
                    double det=uu*vv-uv*uv;
                    if(det<=0.)continue;
                    std::array<double,3> gx{},gy{},prediction{};
                    for(uint32_t c=0;c<3u;++c){
                        gx[c]=(vv*uy[c]-uv*vy[c])/det;gy[c]=(uu*vy[c]-uv*uy[c])/det;
                        prediction[c]=mean[c]-gx[c]*su-gy[c]*sv;
                    }
                    double residual=0.,expected=0.;
                    for(uint32_t k=0;k<count;++k){
                        const auto &a=sites[k];double w=a.w/sw;
                        for(uint32_t c=0;c<3u;++c){
                            double d=double(field[a.id][c])-prediction[c]-gx[c]*a.u-gy[c]*a.v;
                            residual+=w*d*d/3.;
                        }
                        expected+=w*std::max(a.var,floor);
                    }
                    // Empirical-Bayes shrinkage: only suppress variation
                    // consistent with the estimated sampling uncertainty.
                    // Strong unexplained spatial variation retains its data.
                    double signal=std::max(0.,residual-expected*.65);
                    double sigma=std::max(own_var,floor);
                    double blend=chart_gain*.9*sigma/std::max(sigma+2.*signal,1.e-20);
                    if(blend<.02)continue;
                    float4 value=field[i];
                    for(uint32_t c=0;c<3u;++c)value[c]=float(std::max(0.,double(value[c])+blend*(prediction[c]-value[c])));
                    double delta=sq(value-field[i]);
                    out[i]=value;change+=p.area*delta;if(delta>1.e-24)++affected;
                }
            }
            std::lock_guard<std::mutex> lock(total_mutex);
            total_change+=change;total_noise+=noise_mass;total_area+=area_mass;report.nodes+=affected;
        };
        std::vector<std::thread> threads;
        for(uint32_t i=1;i<std::clamp(std::thread::hardware_concurrency(),1u,8u);++i)threads.emplace_back(work);
        work();for(auto &thread:threads)thread.join();
        field.swap(out);
        report.rms=std::sqrt(total_change/std::max(total_area,1.e-30));
        report.noise=std::sqrt(total_noise/std::max(total_area,1.e-30));
        return report;
    }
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
        // Three degree-two quadrature points preserve the exact affine nodal
        // mass while sampling the actual surface rather than its centroid.
        auto triangle_mass=[&](V a,V b,V c,double area){
            emit(a*(2./3.)+b*(1./6.)+c*(1./6.),n,area/3.);
            emit(a*(1./6.)+b*(2./3.)+c*(1./6.),n,area/3.);
            emit(a*(1./6.)+b*(1./6.)+c*(2./3.),n,area/3.);
            ++stats.mass_pieces;
        };
        auto integrate=[&](Poly p){
            if(p.count<3u)return;
            for(uint32_t j=1u;j+1u<p.count;++j){
                V a=p.p[0],b=p.p[j],c=p.p[j+1u],v=cross(b-a,c-a);
                double area=.5*std::sqrt(dot(v,v));
                if(area<=1.e-30)continue;
                triangle_mass(a,b,c,area);
            }
        };
        // Most original detailed triangles are entirely inside one nodal
        // triangle. Avoid polygon clipping for those.
        auto ba=basis(tri.a,n,tri.material),bb=basis(tri.b,n,tri.material),bc=basis(tri.c,n,tri.material);
        if(ba.key==bb.key&&ba.key==bc.key){
            triangle_mass(tri.a,tri.b,tri.c,.5*std::sqrt(area2));return;
        }
        Poly input;input.p[0]=tri.a;input.p[1]=tri.b;input.p[2]=tri.c;input.count=3;
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
            auto p=clip(input,[&](V a){return chart_coordinate(a,tri.material).x-x;});
            p=clip(p,[&](V a){return x+1.-chart_coordinate(a,tri.material).x;});
            p=clip(p,[&](V a){return chart_coordinate(a,tri.material).y-y;});
            p=clip(p,[&](V a){return y+1.-chart_coordinate(a,tri.material).y;});
            if(p.count<3u)continue;
            auto diagonal=[&](V a){V g=chart_coordinate(a,tri.material);return (g.x-x)-(g.y-y);};
            // A nonzero 3D polygon can project onto the chart diagonal.
            // Never integrate a coincident polygon twice.
            bool positive=false,negative=false;
            for(uint32_t j=0;j<p.count;++j){double d=diagonal(p.p[j]);positive|=d>0.;negative|=d<0.;}
            if(!positive||!negative)integrate(p);
            else {integrate(clip(p,diagonal));integrate(clip(p,[&](V a){return -diagonal(a);}));}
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
        auto get_patch=[&](uint32_t key,uint32_t m) {
            const uint64_t k=(uint64_t(m)<<32)|key;
            auto it=ids.find(k);if(it!=ids.end())return it->second;
            if(t.patches.size()>=config.max_patches)throw std::runtime_error("GST internal error: preflight P1 node bound violated");
            uint32_t i=uint32_t(t.patches.size());
            ids.emplace(k,i);t.patches.push_back({key,m});return i;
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
        struct ChartPlan {uint32_t id,axis;double base,coarse,area,importance;bool linear=true;};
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
            double base=std::max(t.cell*.125,size/16000.);
            base=std::max(base,size/16000.);
            // With a step >= twice the chart span, the chart fits in a
            // single lattice cell, at most eight nodes for both sides.
            double detail=std::clamp(component(span,a)/std::max(base,1.e-12),0.,3.);
            plans.push_back({id,a,base,std::max(base,2.*size),m.area,1.+detail,false});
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
        const uint64_t budget=config.max_patches;
        uint64_t used=2ull*plans.size();
        if(used>budget)throw std::runtime_error("GST chart count exceeds minimum two-sided basis budget");
        // Start with two constant nodes per chart. Spend each remaining node
        // on the most valuable *local* resolution improvement, not a global
        // scale that is dictated by hundreds of thousands of tiny ornaments.
        struct Upgrade{double score,scale;uint64_t cost;uint32_t index;};
        auto less=[](const Upgrade &a,const Upgrade &b){
            return a.score==b.score?a.index>b.index:a.score<b.score;
        };
        std::priority_queue<Upgrade,std::vector<Upgrade>,decltype(less)> queue(less);
        std::vector<double> scales(plans.size(),1.);
        std::vector<uint64_t> counts(plans.size(),2u);
        auto propose=[&](uint32_t i){
            const auto &p=plans[i];
            if(p.coarse<=p.base*1.01)return;
            auto next=p;next.linear=true;
            double scale=p.linear?std::max(1.,scales[i]*.5):p.coarse/p.base;
            if(p.linear&&scale>=scales[i])return;
            uint64_t count=node_bound(next,scale);
            uint64_t cost=count>counts[i]?count-counts[i]:0u;
            // Rectangular chart bounds are conservative; favor large charts
            // and upgrades with the largest reduction in spatial cell area.
            double old_step=p.linear?p.base*scales[i]:p.coarse*2.;
            double new_step=p.base*scale;
            double benefit=p.importance*p.area*std::max(0.,old_step-new_step)/p.base;
            queue.push({benefit/double(std::max<uint64_t>(1u,cost)),scale,cost,i});
        };
        for(uint32_t i=0;i<plans.size();++i)propose(i);
        while(!queue.empty()){
            auto u=queue.top();queue.pop();
            if(u.cost>budget-used)continue;
            auto &p=plans[u.index];
            p.linear=true;scales[u.index]=u.scale;
            counts[u.index]+=u.cost;used+=u.cost;
            propose(u.index);
        }
        t.stats.basis_node_bound=used;
        double weighted_scale=0.,linear_area=0.;
        for(uint32_t i=0;i<plans.size();++i){
            const auto &p=plans[i];
            t.materials[p.id].grid=grid_for(p,scales[i]);
            if(!p.linear)++t.stats.constant_charts;
            else{
                weighted_scale+=p.area*scales[i];linear_area+=p.area;
                if(scales[i]>1.+1.e-6)++t.stats.coarsened_charts;
            }
        }
        double multiplier=linear_area>0.?weighted_scale/linear_area:1.;
        t.stats.basis_scale=multiplier;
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
        // participants in the same receiver-space transport solve.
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
                        for(uint32_t k=0;k<spatial_samples;++k){
                            uint32_t h=hash(serial+k*0x9e3779b9u,id+1u);
                            if(serial==1u||double(h)/4294967296.<w/patch.geometry_area){
                                patch.points[k]=SurfaceSite::make(p-t.lo,nn);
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
        // Every node will receive an independently integrated row. No global
        // projected-pixel hash and no first-come first-served pair limit.
        const auto &node_ids=ids;
        auto existing=[&](uint32_t key,uint32_t domain){
            auto it=node_ids.find((uint64_t(domain)<<32)|key);
            return it==node_ids.end()?invalid:it->second;
        };
        // Four matched solar directions. The conservative triangle beam
        // cache accelerates exact visibility; unresolved beams use the BVH.
        // No approximate shadow atlas is built or sampled.
        t.shadow_projection=t.projection(sun_direction(),config.shadow);
        const auto &sp=t.shadow_projection;
        for(uint32_t k=0;k<4u;++k){
            int sx=(k&1u)?1:-1,sy=(k&2u)?1:-1;
            t.solar_projections[k]=t.projection(unit(sp.d+(sp.u*double(sx)+sp.v*double(sy))*.0023213),config.shadow);
        }
        // Original visibility is mandatory for the continuous solver. The
        // old coarse projection source is deliberately not substituted.
        t.stats.visibility_available=build_visibility(t.visibility,t.lo,t.cell,
            size_t(config.visibility_budget_mib)*1048576u);
        t.stats.visibility_triangles=t.visibility.triangles.size();
        t.stats.visibility_bytes=t.visibility.bytes();
        if(!t.stats.visibility_available)throw std::runtime_error("GST P1 requires original model visibility within budget");
        t.build_solar_cache();
        const double eps=std::max(t.cell*1.e-5,1.e-7),limit=std::sqrt(dot(t.hi-t.lo,t.hi-t.lo))+t.cell*2.;
        // Integrate the first reflected bounce directly on the original
        // hit geometry, rather than looking up an interpolated solar source.
        // This decouples sharp source visibility from the compressed matrix.
        std::atomic<uint32_t> next_node{0};
        std::vector<std::thread> threads;
        std::array<V,4> solar_directions{};
        for(uint32_t k=0;k<4u;++k)solar_directions[k]=Visibility::point(vec4(t.solar_projections[k].d));
        // Direct row construction. Each cosine-weighted ray represents
        // exactly 1/N incoming hemispherical measure. Misses are physical
        // escape; hits use the exact source chart and its nodal basis.
        const uint32_t n=uint32_t(t.patches.size());
        const uint64_t link_budget=2ull*config.max_pairs;
        if(link_budget<n)throw std::runtime_error("GST row budget smaller than node count");
        // Allocate before tracing, so late charts never lose transport due to
        // insertion order. Six guaranteed entries, plus area-weighted extras.
        const uint32_t minimum=uint32_t(std::min<uint64_t>(6u,link_budget/n));
        std::vector<double> importance(n);
        double total_importance=0.;
        for(uint32_t i=0;i<n;++i){
            importance[i]=std::sqrt(t.patches[i].area);
            total_importance+=importance[i];
        }
        std::vector<uint32_t> offsets(size_t(n)+1u,0u),lengths(n,0u);
        uint64_t extra=link_budget-uint64_t(minimum)*n;
        for(uint32_t i=0;i<n;++i){
            uint32_t quota=minimum+uint32_t(std::min(96.,std::floor(double(extra)*importance[i]/std::max(total_importance,1.e-30))));
            offsets[i+1u]=offsets[i]+quota;
        }
        // Transport accuracy and coefficient capacity are independent.
        // Area-proportional ray allocation concentrates integration on the
        // surfaces that occupy the image rather than tiny ornamental charts.
        std::vector<double>().swap(importance);
        t.first_solar.resize(n);t.first_emission.resize(n);t.integration_count.resize(n);
        for(auto &v:t.source_variance)v.resize(n);
        std::vector<float4> train_solar(config.statistical_fit?n:0u,make_float4(0.f));
        std::vector<float> train_variance(config.statistical_fit?n:0u,0.f);
        t.col.resize(offsets.back());t.value.resize(offsets.back());
        std::vector<float> escape(n),missing(n),compression(n),compression_radiance(n);
        std::atomic<uint64_t> rays{0},unmapped{0},solar_rays{0};
        std::atomic<uint32_t> compressed{0};
        // Reserve 1/3 of the requested hemisphere budget for independent correction.
        if(uint64_t(config.refinement_ray_budget)<6ull*n)throw std::runtime_error("GST requires at least six rays per receiver node");
        const uint64_t construction_budget=config.physical_correction?
            std::max<uint64_t>(6ull*n,uint64_t(config.refinement_ray_budget)*2u/3u):config.refinement_ray_budget;
        // Independent geometric pilot measures nearby visibility changes.
        // Its rays are charged to the same construction budget.
        const uint32_t pilot=config.adaptive_rays&&construction_budget>=16ull*n?4u:0u;
        const uint64_t main_budget=construction_budget-uint64_t(pilot)*n;
        const uint32_t ray_base=uint32_t(std::min<uint64_t>(12u,main_budget/n));
        const uint64_t extra_rays=main_budget-uint64_t(ray_base)*n;
        std::vector<double> sample_importance(n);
        next_node.store(0);
        auto pilot_rows=[&]{
            for(;;){
                uint32_t first=next_node.fetch_add(32u);if(first>=n)break;
                for(uint32_t i=first;i<std::min(n,first+32u);++i){
                    auto &p=t.patches[i];double proximity=0.,variation=0.,last=-1.;
                    double scale=std::max(t.cell*.02,std::sqrt(p.area));
                    for(uint32_t j=0;j<pilot;++j){
                        const auto &site=p.points[j];
                        V normal=site.normal(),o=site.position()+normal*(eps*3.);
                        V tangent=unit(cross(std::abs(normal.y)>.9?V{1,0,0}:V{0,1,0},normal));
                        V bitangent=cross(normal,tangent);
                        double phi=2.*pi*(double(j)*.25+double(hash(p.material+1u,0xa9d342efu))/4294967296.);
                        V d=unit(tangent*(.70710678118*std::cos(phi))+bitangent*(.70710678118*std::sin(phi))+normal*.70710678118);
                        auto h=t.visibility.trace_cpu(o,d,limit,eps*.1);
                        double value=h.hit?1./(1.+h.distance/scale):0.;
                        proximity=std::max(proximity,value);
                        if(last>=0.)variation=std::max(variation,std::abs(value-last));
                        last=value;
                    }
                    sample_importance[i]=p.area*(1.+3.*proximity+4.*variation);
                }
            }
        };
        threads.clear();
        for(uint32_t i=1;i<std::clamp(std::thread::hardware_concurrency(),1u,8u);++i)threads.emplace_back(pilot_rows);
        pilot_rows();for(auto &thread:threads)thread.join();
        double total_samples=0.;for(double v:sample_importance)total_samples+=v;
        t.stats.pilot_rays=uint64_t(pilot)*n;
        // Shared same-chart, same-side far-field groups. No near-field
        // interaction is replaced by a group on geometric grounds alone.
        struct Group {V center{};double radius=0.,area=0.;};
        std::vector<Group> groups;
        std::vector<uint32_t> parent(n,invalid);
        std::vector<std::pair<uint64_t,uint32_t>> order;
        order.reserve(n);
        for(uint32_t i=0;i<n;++i){
            auto &p=t.patches[i];uint32_t key=p.key;
            uint32_t coarse=((key&16383u)>>2u)|((((key>>14u)&16383u)>>2u)<<14u)|(key&(1u<<28u));
            order.emplace_back((uint64_t(p.material)<<32u)|coarse,i);
        }
        std::sort(order.begin(),order.end());
        t.block_row={0u};
        for(size_t begin=0;begin<order.size();){
            size_t end=begin+1u;while(end<order.size()&&order[end].first==order[begin].first)++end;
            if(config.far_groups&&end-begin>=2u){
                Group g;uint32_t id=uint32_t(groups.size());
                for(size_t j=begin;j<end;++j){
                    auto &p=t.patches[order[j].second];g.center=g.center+p.position_sum;g.area+=p.area;
                }
                g.center=g.center*(1./g.area);
                for(size_t j=begin;j<end;++j){
                    uint32_t i=order[j].second;auto &p=t.patches[i];
                    for(const auto &q:p.points){V d=q.position()-g.center;g.radius=std::max(g.radius,std::sqrt(dot(d,d)));}
                    parent[i]=id;t.block_nodes.push_back(i);t.block_weights.push_back(float(p.area/g.area));
                }
                groups.push_back(g);t.block_row.push_back(uint32_t(t.block_nodes.size()));
            }
            begin=end;
        }
        std::vector<std::pair<uint64_t,uint32_t>>().swap(order);
        std::atomic<uint64_t> grouped_links{0};
        // The cap prevents one very large node monopolizing startup work.
        // Unused allocations are not charged to the measured ray count.
        auto radical_inverse=[](uint32_t x){
            x=(x<<16u)|(x>>16u);
            x=((x&0x55555555u)<<1u)|((x&0xaaaaaaaau)>>1u);
            x=((x&0x33333333u)<<2u)|((x&0xccccccccu)>>2u);
            x=((x&0x0f0f0f0fu)<<4u)|((x&0xf0f0f0f0u)>>4u);
            x=((x&0x00ff00ffu)<<8u)|((x&0xff00ff00u)>>8u);
            return double(x)/4294967296.;
        };
        next_node.store(0);
        auto integrate_rows=[&]{
            uint64_t local_rays=0,local_unmapped=0,local_solar=0,local_grouped=0;uint32_t local_compressed=0;
            struct Link{uint32_t first;double second,energy,proximity;};
            struct Measure{double low=1.e300,high=0.;uint32_t count=0;};
            std::vector<Link> entries,compact;
            std::unordered_map<uint32_t,Measure> measured;
            entries.reserve(384);compact.reserve(128);
            for(;;){
                uint32_t first=next_node.fetch_add(32u);
                if(first>=n)break;
                for(uint32_t i=first;i<std::min(n,first+32u);++i){
                    const auto &p=t.patches[i];
                    uint32_t quota=offsets[i+1u]-offsets[i];
                    uint32_t count=ray_base+uint32_t(std::min(500.,std::floor(double(extra_rays)*sample_importance[i]/std::max(total_samples,1.e-30))));
                    t.integration_count[i]=count;
                    // Divide directions into interleaved spatial samples;
                    // stratify radius over the whole hemisphere at each site.
                    entries.clear();compact.clear();
                    double escaped=0.,lost=0.,half_sun[2]{},half_count[2]{};
                    float4 first_solar=make_float4(0.f),first_emission=make_float4(0.f);
                    double square_s=0.,square_e=0.,train_square=0.;
                    float4 train=make_float4(0.f);
                    const auto &receiver=t.material(p.material);
                    // Common random numbers on the same chart side reduce
                    // artificial node-to-node variation on planar surfaces.
                    uint32_t chart_seed=hash(p.material+1u,(p.key>>28u)^0x83a21f41u);
                    double phase=double(chart_seed)/4294967296.;
                    double radial_phase=double(hash(chart_seed,0x294a3d79u))/4294967296.;
                    double compression_phase=double(hash(i+1u,0x76bd35c1u))/4294967296.;
                    auto fract=[](double x){return x-std::floor(x);};
                    for(uint32_t j=0;j<count;++j){
                        uint32_t sample=j%(spatial_samples/2u),angular=j/(spatial_samples/2u);
                        V normal=p.points[sample].normal();
                        V origin=p.points[sample].position()+normal*(eps*3.);
                        V tangent=unit(cross(std::abs(normal.y)>.9?V{1,0,0}:V{0,1,0},normal));
                        V bitangent=cross(normal,tangent);
                        // A progressive two-dimensional low-discrepancy
                        // sequence, shifted independently at each spatial
                        // sample. All prefixes cover the hemisphere.
                        uint32_t half=j&1u;
                        // Two disjoint spatial subsets and independently
                        // shifted angular sequences for split validation.
                        double u=fract(radical_inverse(angular)+radial_phase+sample*.7548776662466927+
                            double(half)*double(hash(chart_seed,0xe15d739bu))/4294967296.);
                        double phi=2.*pi*fract((angular+.5)*.6180339887498949+phase+sample*.5698402909980532+
                            double(half)*double(hash(chart_seed,0x3c5177a1u))/4294967296.);
                        V d=unit(tangent*(std::sqrt(u)*std::cos(phi))+bitangent*(std::sqrt(u)*std::sin(phi))+normal*std::sqrt(1.-u));
                        auto hit=t.visibility.trace_cpu(origin,d,limit,eps*.1);
                        ++local_rays;
                        half_count[half]+=1.;
                        const double w=1./count;
                        if(!hit.hit){escaped+=w;continue;}
                        V point=origin+d*hit.distance;
                        const auto &source=t.material(hit.material);
                        double sunlight=0.;
                        // All four discrete solar directions at the actual
                        // hit point, not at a cache node. Use the same light
                        // and geometric-normal convention as the reference.
                        V shadow_origin=point+hit.normal*(eps*3.);
                        for(const V direction:solar_directions){
                            double cosine=dot(hit.normal,direction);
                            if(cosine<=1.e-4)continue;
                            ++local_solar;
                            if(!t.visibility.trace_cpu(shadow_origin,direction,limit,eps*.1,true).hit)
                                sunlight+=cosine/(4.*pi);
                        }
                        auto sample_s=receiver.rho*source.rho*float(sunlight);
                        auto sample_e=receiver.rho*source.emission;
                        first_solar+=sample_s*float(w);
                        first_emission+=sample_e*float(w);
                        if(half==0u&&config.statistical_fit)train+=sample_s;
                        for(uint32_t c=0;c<3u;++c){
                            square_s+=double(sample_s[c])*sample_s[c];
                            if(half==0u&&config.statistical_fit)train_square+=double(sample_s[c])*sample_s[c];
                            square_e+=double(sample_e[c])*sample_e[c];
                        }
                        half_sun[half]+=sunlight*pi*(double(source.rho.x)+source.rho.y+source.rho.z)/3.;
                        auto b=t.basis(point+t.lo,hit.normal,hit.material);
                        for(uint32_t k=0;k<3u;++k){
                            double f=b.weight[k];if(f<=1.e-12)continue;
                            uint32_t target=existing(b.key[k],hit.material);
                            if(target==invalid){lost+=w*f;++local_unmapped;continue;}
                            double energy=sunlight*std::max({double(source.rho.x),double(source.rho.y),double(source.rho.z)})+
                                std::max({double(source.emission.x),double(source.emission.y),double(source.emission.z)});
                            entries.push_back({target,w*f,w*f*energy,w*f/(1.+hit.distance/std::max(t.cell*.02,std::sqrt(p.area)))});
                        }
                    }
                    t.first_solar[i]=first_solar;
                    t.first_emission[i]=first_emission;
                    if(config.statistical_fit){
                        uint32_t samples=(count+1u)/2u;
                        train_solar[i]=train/float(samples);
                        auto v=train_solar[i];
                        double norm=double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z;
                        train_variance[i]=float(std::max(0.,train_square/samples-norm)/(3.*std::max(1u,samples-1u)));
                    }
                    double norm_s=0.,norm_e=0.;
                    for(uint32_t c=0;c<3u;++c){
                        norm_s+=double(first_solar[c])*first_solar[c];
                        norm_e+=double(first_emission[c])*first_emission[c];
                    }
                    t.source_variance[0][i]=float(std::max(0.,square_s/count-norm_s)/(3.*std::max(1u,count-1u)));
                    t.source_variance[1][i]=float(std::max(0.,square_e/count-norm_e)/(3.*std::max(1u,count-1u)));
                    std::sort(entries.begin(),entries.end(),[](auto a,auto b){return a.first<b.first;});
                    for(auto e:entries){
                        if(!compact.empty()&&compact.back().first==e.first){compact.back().second+=e.second;compact.back().energy+=e.energy;compact.back().proximity+=e.proximity;}
                        else compact.push_back(e);
                    }
                    if(compact.size()>quota){
                        V c=p.position_sum*(1./p.area);
                        measured.clear();
                        for(const auto &e:compact){
                            uint32_t g=parent[e.first];if(g==invalid)continue;
                            auto &m=measured[g];double energy=e.energy/e.second;
                            m.low=std::min(m.low,energy);m.high=std::max(m.high,energy);++m.count;
                        }
                        for(auto &e:compact){
                            uint32_t g=parent[e.first];if(g==invalid)continue;
                            V delta=groups[g].center-c;const auto &m=measured.at(g);
                            // Preserve observed lighting discontinuities.
                            if(m.count>=2u&&m.high-m.low<.05*std::max(.01,m.high)&&
                               dot(delta,delta)>64.*groups[g].radius*groups[g].radius&&groups[g].radius>0.){
                                e.first=g|group_bit;++local_grouped;
                            }
                        }
                        std::sort(compact.begin(),compact.end(),[](auto a,auto b){return a.first<b.first;});
                        size_t used=0;
                        for(auto e:compact){
                            if(used&&compact[used-1u].first==e.first){compact[used-1u].second+=e.second;compact[used-1u].energy+=e.energy;compact[used-1u].proximity+=e.proximity;}
                            else compact[used++]=e;
                        }
                        compact.resize(used);
                    }
                    double retained=0.;for(auto e:compact)retained+=e.second;
                    double error=0.,radiance_error=0.;
                    uint32_t at=offsets[i];
                    if(compact.size()<=quota){
                        for(auto e:compact){t.col[at]=e.first;t.value[at++]=float(e.second);}
                    }else{
                        ++local_compressed;
                        // Preserve the strongest half of each row exactly.
                        // Systematically resample the remaining coefficient
                        // mass, preserving total incoming measure (no darkening).
                        std::sort(compact.begin(),compact.end(),[](auto a,auto b){
                            double x=(a.energy+.01*a.second)*(1.+2.*a.proximity/a.second),
                                y=(b.energy+.01*b.second)*(1.+2.*b.proximity/b.second);
                            return x==y?a.first<b.first:x>y;
                        });
                        uint32_t keep=quota/2u,slots=quota-keep;
                        double tail=retained;
                        for(uint32_t k=0;k<keep;++k){
                            auto e=compact[k];t.col[at]=e.first;t.value[at++]=float(e.second);tail-=e.second;
                        }
                        double step=tail/slots,cumulative=compact[keep].second;
                        uint32_t k=keep,previous=invalid;
                        for(uint32_t j=0;j<slots;++j){
                            double target=(j+compression_phase)*step;
                            while(k+1u<compact.size()&&target>=cumulative)cumulative+=compact[++k].second;
                            auto id=compact[k].first;
                            if(id==previous)t.value[at-1u]+=float(step);
                            else {t.col[at]=id;t.value[at++]=float(step);previous=id;}
                        }
                        // Exact L1 coefficient distortion for the compressed tail.
                        uint32_t j=offsets[i]+keep;
                        for(uint32_t k=keep;k<compact.size();++k){
                            double actual=0.;
                            if(j<at&&t.col[j]==compact[k].first)actual=t.value[j++];
                            double delta=std::abs(actual-compact[k].second);
                            error+=delta;radiance_error+=delta*compact[k].energy/compact[k].second;
                        }
                    }
                    lengths[i]=at-offsets[i];
                    escape[i]=float(escaped);missing[i]=float(lost);compression[i]=float(error);compression_radiance[i]=float(radiance_error);
                    // The split estimate is a sampled first-bounce solar
                    // diagnostic, not a claim of exact transport convergence.
                    double split=std::abs(half_sun[0]/std::max(1.,half_count[0])-half_sun[1]/std::max(1.,half_count[1]));
                    t.quality[i]=float(std::clamp(std::max({lost,split,error*.5}),0.,1.));
                }
            }
            rays.fetch_add(local_rays);unmapped.fetch_add(local_unmapped);compressed.fetch_add(local_compressed);solar_rays.fetch_add(local_solar);grouped_links.fetch_add(local_grouped);
        };
        threads.clear();
        for(uint32_t i=1;i<std::clamp(std::thread::hardware_concurrency(),1u,8u);++i)threads.emplace_back(integrate_rows);
        integrate_rows();for(auto &thread:threads)thread.join();
        // Pack the fixed reservations in place. Forward compaction cannot
        // overwrite an unconsumed row since every length <= its reservation.
        t.row.resize(size_t(n)+1u);
        uint32_t cursor=0;
        double escaped_mass=0.,missing_mass=0.,compression_mass=0.,radiance_mass=0.;
        for(uint32_t i=0;i<n;++i){
            t.row[i]=cursor;
            double row_sum=0.;
            for(uint32_t j=0;j<lengths[i];++j){
                t.col[cursor]=t.col[offsets[i]+j];t.value[cursor]=t.value[offsets[i]+j];
                row_sum+=t.value[cursor];++cursor;
            }
            // Every sampled hemisphere must close, including true escape and
            // explicitly measured missing basis support, even after compression.
            double closure=std::abs(1.-row_sum-escape[i]-missing[i]);
            t.stats.max_row_closure=std::max(t.stats.max_row_closure,closure);
            if(!std::isfinite(closure)||closure>1.e-5)throw std::runtime_error("GST receiver row mass closure failed");
            escaped_mass+=t.patches[i].area*escape[i];missing_mass+=t.patches[i].area*missing[i];
            compression_mass+=t.patches[i].area*compression[i];radiance_mass+=t.patches[i].area*compression_radiance[i];
            if(t.quality[i]>.01f)++t.stats.unresolved_seeds;
        }
        t.row[n]=cursor;t.col.resize(cursor);t.value.resize(cursor);
        t.incident_row.assign(size_t(n)+1u,0u);
        t.stats.far_blocks=groups.size();t.stats.compressed_pairs=grouped_links.load();
        t.stats.mean_escape=escaped_mass/mass;t.stats.mean_missing=missing_mass/mass;
        t.stats.mean_compression_l1=compression_mass/mass;
        t.stats.mean_compression_radiance=radiance_mass/mass;
        t.stats.integrated_seeds=n;t.stats.refinement_rays=rays.load()+t.stats.pilot_rays;
        t.stats.solar_quadrature_rays=solar_rays.load();
        t.stats.refinement_unmapped=unmapped.load();t.stats.compressed_rows=compressed.load();
        std::fprintf(stderr,"GST: max receiver row mass closure error %.8g\n",t.stats.max_row_closure);
        std::fprintf(stderr,"GST: %u receiver rows, %u links, %llu rays, %llu compressed rows; area-weighted escape %.6f missing %.6f compression L1 %.6f\n",
            n,cursor,(unsigned long long)t.stats.refinement_rays,(unsigned long long)t.stats.compressed_rows,
            t.stats.mean_escape,t.stats.mean_missing,t.stats.mean_compression_l1);
        std::unordered_map<uint64_t,uint32_t>().swap(ids);
        for(uint32_t i=0;i<n;++i){
            const auto &p=t.patches[i];const auto &m=t.material(p.material);
            t.rho.push_back(m.rho);t.emission.push_back(m.emission);
            double sum=0.;for(uint32_t j=t.row[i];j<t.row[i+1];++j)sum+=t.value[j];
            for(uint32_t j=t.incident_row[i];j<t.incident_row[i+1];++j)sum+=t.incident_weights[j];
            t.stats.max_row=std::max(t.stats.max_row,sum);
            if(sum>1.00001)throw std::runtime_error("GST nonconservative receiver row");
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
        if(config.statistical_fit){
            // Evaluate the source estimator against the other spatial and
            // angular half before fitting all samples. This is a paired
            // first-reflection check, not a path-traced error measurement.
            auto predicted=train_solar;
            t.fit_field(predicted,train_variance,false);
            struct Risk{double raw=0.,fit=0.,area=0.;uint32_t count=0;};
            std::vector<Risk> risk(t.materials.size());
            double raw=0.,fit=0.,weight=0.;
            for(uint32_t i=0;i<n;++i){
                auto &p=t.patches[i];if(t.material(p.material).grid.w<=0.f)continue;
                uint32_t total=t.integration_count[i],a=(total+1u)/2u,b=total-a;
                if(!b)continue;
                double before=0.,after=0.;
                for(uint32_t c=0;c<3u;++c){
                    double held=(double(t.first_solar[i][c])*total-double(train_solar[i][c])*a)/b;
                    double d0=train_solar[i][c]-held,d1=predicted[i][c]-held;
                    before+=d0*d0/3.;after+=d1*d1/3.;
                }
                auto &q=risk[p.material];q.raw+=p.area*before;q.fit+=p.area*after;q.area+=p.area;++q.count;
                raw+=p.area*before;fit+=p.area*after;weight+=p.area;++t.stats.source_holdout_nodes;
            }
            t.stats.source_holdout_raw_rms=std::sqrt(raw/std::max(weight,1.e-30));
            t.stats.source_holdout_fit_rms=std::sqrt(fit/std::max(weight,1.e-30));
            // Reject statistically unhelpful source fits on sufficiently
            // represented charts. A small margin avoids reacting to ties.
            t.chart_fit_gain.assign(t.materials.size(),1.f);
            for(uint32_t i=0;i<risk.size();++i){
                const auto &q=risk[i];
                if(q.count>=32u&&q.fit>q.raw*1.05+q.area*1.e-16){
                    t.chart_fit_gain[i]=0.f;++t.stats.source_fit_rejected_charts;
                }
            }
            std::vector<float4>().swap(predicted);std::vector<float4>().swap(train_solar);
            std::vector<float>().swap(train_variance);
            std::fprintf(stderr,"GST: first-bounce split holdout RMS raw %.6g / fit %.6g (%llu nodes, %llu rejected charts)\n",
                t.stats.source_holdout_raw_rms,t.stats.source_holdout_fit_rms,
                (unsigned long long)t.stats.source_holdout_nodes,(unsigned long long)t.stats.source_fit_rejected_charts);
            for(uint32_t mode=0;mode<2u;++mode){
                auto fit=t.fit_field(mode?t.first_emission:t.first_solar,t.source_variance[mode],false,mode==0u);
                t.stats.source_fit_rms[mode]=fit.rms;t.stats.source_noise_rms[mode]=fit.noise;t.stats.source_fit_nodes[mode]=fit.nodes;
                std::fprintf(stderr,"GST: source %u estimated sample SE %.6g, affine-fit change RMS %.6g, %llu fitted nodes\n",
                    mode,fit.noise,fit.rms,(unsigned long long)fit.nodes);
            }
        }
        // Keep the visibility accelerator within a separately reported budget.
        // If a scene exceeds it, the old projected visibility remains explicit;
        // never advertise exact visibility when the original model is absent.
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
    float epsilon_,trace_distance_;
    uint32_t node_count_=0;
    bool exact_visibility_=false,solar_cache_available_=false,gradients_ready_=false,details_ready_=false;
    uint32_t detail_mask_=0,detail_probe_=0;
    size_t bytes_=0;
    lcompute::Buffer<uint4> table_;
    lcompute::Buffer<uint32_t> row_,col_,block_row_,block_nodes_,incident_row_,incident_side_;
    lcompute::Buffer<float> block_weights_,incident_weights_;
    lcompute::Buffer<float4> block_means_;
    lcompute::Buffer<float> value_;
    lcompute::Buffer<uint32_t> solar_indices_;
    lcompute::Buffer<uint4> solar_beams_;
    lcompute::Buffer<float4> solar_params_;
    lcompute::Buffer<float4> visibility_nodes_,visibility_vertices_;
    lcompute::Buffer<uint4> visibility_triangles_;
    lcompute::Buffer<float> residual_;
    lcompute::Buffer<float4> rho_,first_solar_,first_emission_,source_rho_,source_emission_,b_[2],response_[2],basis_meta_;
    lcompute::Buffer<float> node_quality_;
    lcompute::Buffer<uint4> gradients_,detail_table_;
    lcompute::Buffer<float4> detail_solar_,detail_emission_;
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
        Float4 s=first_solar_->read(i);
        if_(mode==1u,[&]{s=first_emission_->read(i);});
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
         epsilon_(float(std::max(t.cell*1.e-5,1.e-7))),
         trace_distance_(float(std::sqrt(dot(t.hi-t.lo,t.hi-t.lo))+t.cell*2.)),
         node_count_(uint32_t(t.visibility.nodes.size()/2)),
         exact_visibility_(t.stats.visibility_available),solar_cache_available_(!t.solar_beams.empty()),stats(t.stats) {
        using namespace lcompute;
        table_=upload(t.table);row_=upload(t.row);col_=upload(t.col);value_=upload(t.value);
        basis_meta_=upload(t.basis_meta);node_quality_=upload(t.quality);
        block_row_=upload(t.block_row);block_nodes_=upload(t.block_nodes);block_weights_=upload(t.block_weights);
        incident_row_=upload(t.incident_row);incident_side_=upload(t.incident_side);incident_weights_=upload(t.incident_weights);
        const uint32_t sides=uint32_t(t.block_row.size()-1u);
        block_means_=alloc<float4>(std::max(1u,sides));
        rho_=upload(t.rho);first_solar_=upload(t.first_solar);first_emission_=upload(t.first_emission);
        source_rho_=upload(t.source_rho);source_emission_=upload(t.source_emission);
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
        // Solve the indirect-only field I = H + R F I. H is the first
        // reflection integrated using original hit positions and solar
        // visibility. Only subsequent reflections use the compressed matrix.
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
                    {
                         UInt target=col_->read(j);
                         Float4 v=lcompute::make_float4(0.f);
                         if(sides){
                             if_((target&group_bit)!=0u,[&]{v=block_means_->read(target&~group_bit);})
                             .else_([&]{v=b_[a]->read(target);});
                         }else v=b_[a]->read(target);
                         sum+=v*value_->read(j);
                    }
                if(sides)for(auto j:lcompute::dynamic_range(incident_row_->read(i),incident_row_->read(i+1u)))
                    sum+=block_means_->read(incident_side_->read(j))*incident_weights_->read(j);
                b_[c]->write(i,source(i,mode)+rho_->read(i)*sum);
            });
        }
        auto finish=gpu_.compile<1>([&](UInt mode,UInt parity){
            UInt i=dispatch_id().x;Float4 b=b_[0]->read(i);
            if_(parity!=0u,[&]{b=b_[1]->read(i);});
            Float4 r=max(b,lcompute::make_float4(0.f));
            if_(mode==0u,[&]{response_[0]->write(i,r);});
            if_(mode==1u,[&]{response_[1]->write(i,r);});

        });
        // Determine the required bounce count using the residual of the
        // actual discrete operator; then execute and verify that GPU solve.
        std::vector<float> local_residual(n_,0.f);
        for(uint32_t mode=0;mode<2;++mode){
            std::vector<float4> d(n_),b(n_),next(n_),actual(n_),means(sides);
            for(uint32_t i=0;i<n_;++i){
                d[i]=mode==1?t.first_emission[i]:t.first_solar[i];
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
                    for(uint32_t j=t.row[i];j<t.row[i+1];++j)sum+=((t.col[j]&group_bit)?means[t.col[j]&~group_bit]:b[t.col[j]])*t.value[j];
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
                double ref=std::max(0.f,b[i][c]),out=actual[i][c];
                if(!std::isfinite(out))throw std::runtime_error("GST nonfinite GPU response");
                e+=(out-ref)*(out-ref);r+=ref*ref;
            }
            double rel=std::sqrt(e/std::max(r,1.e-20));
            std::fprintf(stderr,"GST: GPU response %u relative L2 %.8g\n",mode,rel);
            if(rel>1.e-3&&e>1.e-12)throw std::runtime_error("GST GPU response validation failed");
        }
        // Independent, GPU-accelerated defect correction. The base CSR
        // solve is unchanged. Reserve disjoint spatial reservoirs and new
        // angular samples; use the existing matrix as a preconditioner.
        if(t.cfg.physical_correction&&t.cfg.max_iterations&&t.cfg.correction_iterations){
            const uint64_t budget=t.cfg.refinement_ray_budget>stats.refinement_rays?
                t.cfg.refinement_ray_budget-stats.refinement_rays:0u;
            constexpr uint32_t samples=48u,batch=2048u,sites=spatial_samples/2u;
            uint32_t selected=uint32_t(std::min<uint64_t>(n_,(t.cfg.local_details?budget*3u/4u:budget)/samples));
            if(selected){
                std::vector<uint32_t> candidates(n_);
                for(uint32_t i=0;i<n_;++i)candidates[i]=i;
                auto score=[&](uint32_t i){
                    const auto &p=t.patches[i];
                    // Prefer high uncertainty, large visible supports and
                    // small sample counts; include a floor for dark receivers.
                    double source=std::max({double(t.first_solar[i].x),double(t.first_solar[i].y),
                        double(t.first_solar[i].z),double(t.first_emission[i].x),
                        double(t.first_emission[i].y),double(t.first_emission[i].z)});
                    return std::sqrt(p.area)*(0.02+double(t.quality[i])+std::sqrt(source))/
                        std::sqrt(double(std::max(1u,t.integration_count[i])));
                };
                if(selected<n_)std::nth_element(candidates.begin(),candidates.begin()+selected,candidates.end(),
                    [&](uint32_t a,uint32_t b){double x=score(a),y=score(b);return x==y?a<b:x>y;});
                candidates.resize(selected);
                std::sort(candidates.begin(),candidates.end());
                auto positions=alloc<float4>(size_t(batch)*sites);
                auto normals=alloc<float4>(size_t(batch)*sites);
                auto guides=alloc<float4>(batch);
                auto indices=alloc<uint32_t>(batch);
                auto out_s=alloc<float4>(batch),out_e=alloc<float4>(batch);
                auto counts=alloc<uint32_t>(batch);
                auto gather=gpu_.compile<1>([&](){
                    UInt k=dispatch_id().x,id=indices->read(k);
                    Float3 solar=lcompute::make_float3(0.f),emit=lcompute::make_float3(0.f);
                    Float square_s=0.f,square_e=0.f;UInt shadow_rays=0u;
                    Float4 guide=guides->read(k);
                    UInt seed=random_bits(id^0xb8a7f291u);
                    Float4 origin=lo_;
                    for(auto j:lcompute::dynamic_range(samples)){
                        UInt site=k*sites+j%sites;
                        Float3 p=positions->read(site).xyz(),n=normals->read(site).xyz();
                        Float3 axis=lcompute::make_float3(0.f,1.f,0.f);
                        if_(abs(n.y)>.9f,[&]{axis=lcompute::make_float3(1.f,0.f,0.f);});
                        Float3 tangent=normalize(cross(axis,n)),bitangent=cross(n,tangent);
                        Float u=random(seed),phi=2.f*float(pi)*random(seed);
                        Float3 d=normalize(tangent*(sqrt(u)*cos(phi))+bitangent*(sqrt(u)*sin(phi))+n*sqrt(1.f-u));
                        // Mixture of cosine hemisphere and a cone aimed at a
                        // high-value cached target. Balance PDF preserves the
                        // original cosine integral, including cone misses.
                        Float3 g=guide.xyz()-p;
                        Float g2=dot(g,g);
                        Float mix=0.f;
                        if_((guide.w>0.f)&(g2>epsilon_*epsilon_),[&]{mix=.25f;});
                        g=g/sqrt(max(g2,1.e-20f));
                        constexpr float cone_cos=.8660254037844386f;
                        if_(random(seed)<mix,[&]{
                            Float3 a=lcompute::make_float3(0.f,1.f,0.f);
                            if_(abs(g.y)>.9f,[&]{a=lcompute::make_float3(1.f,0.f,0.f);});
                            Float3 t=normalize(cross(a,g)),b=cross(g,t);
                            Float z=1.f-u*(1.f-cone_cos),r=sqrt(max(0.f,1.f-z*z));
                            d=normalize(g*z+t*(r*cos(phi))+b*(r*sin(phi)));
                        });
                        Float cosine=max(0.f,dot(n,d));
                        Float pdf=(1.f-mix)*cosine*float(1./pi);
                        if_(dot(g,d)>=cone_cos,[&]{pdf+=mix*float(1./(2.*pi*(1.-cone_cos)));});
                        Float weight=cosine*float(1./pi)/max(pdf,1.e-20f);
                        Float3 a=lcompute::make_float3(0.f),b=lcompute::make_float3(0.f);
                        if_(cosine>0.f,[&]{
                            Float3 o=p+n*(epsilon_*3.f);
                            auto h=trace(o,d,trace_distance_,0u,lcompute::make_float3(0.f),false);
                            if_(h.hit,[&]{
                                Float3 q=o+d*h.t+origin.xyz();
                                auto cached=sample_nodal(q,h.normal,h.material,lcompute::make_float3(1.f));
                                Float direct_factor=0.f;
                                for(auto light:lcompute::dynamic_range(4u)){
                                    Float3 wi=solar_params_->read(light*4u+2u).xyz();
                                    Float c=dot(h.normal,wi);
                                    if_(c>1.e-4f,[&]{
                                        shadow_rays+=1u;
                                        auto block=trace(q-origin.xyz()+h.normal*(epsilon_*3.f),wi,
                                            trace_distance_,0u,lcompute::make_float3(0.f),false,true);
                                        if_(!block.hit,[&]{direct_factor+=c*float(.25/pi);});
                                    });
                                }
                                a=(cached.solar+material_rho(h.material)*direct_factor)*weight;
                                b=(cached.emissive+material_emission(h.material))*weight;
                            });
                        });
                        Float3 rho=rho_->read(id).xyz();a*=rho;b*=rho;
                        solar+=a;emit+=b;square_s+=dot(a,a);square_e+=dot(b,b);
                    }
                    solar/=float(samples);emit/=float(samples);
                    Float se_s=max(0.f,square_s/float(samples)-dot(solar,solar))/float(samples-1u);
                    Float se_e=max(0.f,square_e/float(samples)-dot(emit,emit))/float(samples-1u);
                    out_s->write(k,lcompute::make_float4(solar-response_[0]->read(id).xyz(),se_s));
                    out_e->write(k,lcompute::make_float4(emit-response_[1]->read(id).xyz(),se_e));
                    counts->write(k,shadow_rays);
                });
                std::vector<float4> pos(size_t(batch)*sites),nor(size_t(batch)*sites),guide(batch),solar(batch),emit(batch);
                std::vector<uint32_t> id(batch),shadow_count(batch);
                std::array<std::vector<float4>,2> defect{std::vector<float4>(n_,make_float4(0.f)),
                    std::vector<float4>(n_,make_float4(0.f))};
                double error=0.,variance=0.,correction=0.,area=0.;
                for(uint32_t start=0;start<selected;start+=batch){
                    uint32_t size=std::min(batch,selected-start);
                    for(uint32_t k=0;k<size;++k){
                        uint32_t i=candidates[start+k];id[k]=i;
                        const auto &p=t.patches[i];
                        for(uint32_t j=0;j<sites;++j){pos[k*sites+j]=vec4(p.points[j+sites].position());nor[k*sites+j]=vec4(p.points[j+sites].normal());}
                        double best=0.;guide[k]=make_float4(0.f);
                        for(uint32_t j=t.row[i];j<t.row[i+1u];++j){
                            uint32_t target=t.col[j];
                            if(target&group_bit){
                                uint32_t g=target&~group_bit;
                                if(t.block_row[g]==t.block_row[g+1u])continue;
                                target=t.block_nodes[t.block_row[g]];
                            }
                            auto &q=t.patches[target];
                            auto h=t.first_solar[target]+t.first_emission[target];
                            double value=t.value[j]*std::max({double(h.x),double(h.y),double(h.z)});
                            if(value>best){best=value;guide[k]=vec4(q.position_sum*(1./q.area),1.f);}
                        }
                    }
                    stream_<<positions.copy_from(pos.data())<<normals.copy_from(nor.data())<<guides.copy_from(guide.data())
                        <<indices.copy_from(id.data())<<gather().dispatch(size)
                        <<out_s.copy_to(solar.data())<<out_e.copy_to(emit.data())<<counts.copy_to(shadow_count.data())<<lcompute::synchronize();
                    for(uint32_t k=0;k<size;++k){
                        uint32_t i=id[k];double a=t.patches[i].area;area+=a;
                        stats.correction_solar_rays+=shadow_count[k];
                        for(uint32_t mode=0;mode<2u;++mode){
                            auto v=mode?emit[k]:solar[k];
                            double e=double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z;
                            double se=std::max(0.,double(v.w));
                            if(!std::isfinite(e)||!std::isfinite(se))throw std::runtime_error("GST nonfinite physical residual");
                            // A damped, noise-aware correction, not an
                            // assertion that the measured residual is exact.
                            double trust=.65*e/std::max(e+se,1.e-20);
                            defect[mode][i]=make_float4(float(v.x*trust),float(v.y*trust),float(v.z*trust),0.f);
                            error+=a*e;variance+=a*se;correction+=a*e*trust*trust;
                            // Keep physical defect statistics separate from the base algebraic residual.
                        }
                    }
                }
                stats.correction_nodes=selected;stats.correction_rays=uint64_t(selected)*samples;
                stats.physical_residual_rms=std::sqrt(error/std::max(6.*area,1.e-30));
                stats.physical_residual_se=std::sqrt(variance/std::max(6.*area,1.e-30));
                stats.correction_rms=std::sqrt(correction/std::max(6.*area,1.e-30));
                gather=decltype(gather){};
                release(positions);release(normals);release(guides);release(indices);release(out_s);release(out_e);release(counts);
                // Solve signed delta = defect + R F delta with the existing
                // matrix. Do not clamp negative corrections during iteration.
                auto add_correction=gpu_.compile<1>([&](UInt mode,UInt parity){
                    UInt i=dispatch_id().x;Float4 delta=b_[0]->read(i);
                    if_(parity!=0u,[&]{delta=b_[1]->read(i);});
                    if_(mode==0u,[&]{response_[0]->write(i,max(response_[0]->read(i)+delta,lcompute::make_float4(0.f)));});
                    if_(mode==1u,[&]{response_[1]->write(i,max(response_[1]->read(i)+delta,lcompute::make_float4(0.f)));});
                });
                stream_<<first_solar_.copy_from(defect[0].data())<<first_emission_.copy_from(defect[1].data());
                for(uint32_t mode=0;mode<2u;++mode){
                    stream_<<prepare(mode).dispatch(n_);
                    for(uint32_t j=0;j<t.cfg.correction_iterations;++j){
                        if(sides)stream_<<reduce[j%2u]().dispatch(sides);
                        stream_<<step[j%2u](mode).dispatch(n_);
                    }
                    stream_<<add_correction(mode,t.cfg.correction_iterations%2u).dispatch(n_);
                }
                stream_<<lcompute::synchronize();
                std::fprintf(stderr,"GST: independent correction %u nodes / %llu hemisphere rays / %llu shadow rays; pre-correction RMS %.6g, SE %.6g, applied defect RMS %.6g\n",
                    selected,(unsigned long long)stats.correction_rays,(unsigned long long)stats.correction_solar_rays,
                    stats.physical_residual_rms,stats.physical_residual_se,stats.correction_rms);
            }
        }
        if(t.cfg.statistical_fit){
            for(uint32_t mode=0;mode<2u;++mode){
                std::vector<float4> field(n_);
                stream_<<response_[mode].copy_to(field.data())<<lcompute::synchronize();
                auto fit=t.fit_field(field,t.source_variance[mode],true);
                stats.field_fit_rms[mode]=fit.rms;stats.field_fit_nodes[mode]=fit.nodes;
                stream_<<response_[mode].copy_from(field.data())<<lcompute::synchronize();
                std::fprintf(stderr,"GST: response %u affine-fit change RMS %.6g, %llu fitted nodes\n",
                    mode,fit.rms,(unsigned long long)fit.nodes);
            }
        }
        for(uint32_t i=native_;i<n_;++i)local_residual[i]=1.f;
        residual_=upload(local_residual);
        // Fixed geometry and material reflectance: two independent fields.
        // Destroy construction-only shaders and buffers after synchronization.
        prepare=Shader1D<uint32_t>{};
        finish=Shader1D<uint32_t,uint32_t>{};
        for(auto &s:step)s=Shader1D<uint32_t>{};
        for(auto &s:reduce)s=Shader1D<>{};
        release(row_);release(col_);release(value_);release(rho_);release(first_solar_);release(first_emission_);
        release(block_row_);release(block_nodes_);release(block_weights_);release(incident_row_);
        release(incident_side_);release(incident_weights_);release(block_means_);
        for(auto &b:b_)release(b);
        // Monotone chart-local Hermite slopes, quantized relative to the
        // nodal radiance. Four packed words per node (16 bytes), no extra
        // rays, no screen-space smoothing. Respect the runtime memory cap.
        if(t.cfg.gradient_reconstruction&&bytes_+size_t(n_)*sizeof(uint4)<=size_t(t.cfg.runtime_budget_mib)*1048576u){
            std::vector<uint4> packed(n_,make_uint4(0u));
            auto lookup=[&](uint32_t key,uint32_t domain){
                uint32_t mask=uint32_t(t.table.size()-1u),h=hash(key,domain);
                for(uint32_t k=0;k<t.stats.max_probe;++k){
                    auto e=t.table[(h+k)&mask];if(!e.z)break;
                    if(e.x==key&&e.y==domain)return e.z-1u;
                }
                return invalid;
            };
            auto encode=[](const float4 &v,const float4 &a,const float4 &b){
                uint32_t bits=0u;
                for(uint32_t c=0;c<3u;++c){
                    double x=double(v[c])-a[c],y=double(b[c])-v[c];
                    double slope=x*y>0.?std::copysign(std::min(std::abs(x),std::abs(y)),x):0.;
                    double q=std::clamp(slope/std::max(double(v[c]),1.e-20),-2.,2.);
                    uint32_t byte=uint32_t(std::lround(q*63.5+127.));
                    bits|=byte<<(c*8u);
                }
                return bits;
            };
            constexpr uint32_t zero=0x007f7f7fu;
            for(uint32_t mode=0;mode<2u;++mode){
                std::vector<float4> field(n_);
                stream_<<response_[mode].copy_to(field.data())<<lcompute::synchronize();
                for(uint32_t i=0;i<n_;++i){
                    const auto &p=t.patches[i];
                    uint32_t x=p.key&16383u,y=(p.key>>14u)&16383u;
                    auto derivative=[&](bool vertical){
                        uint32_t coord=vertical?y:x;
                        if(!coord||coord>=16383u)return zero;
                        uint32_t step=vertical?1u<<14u:1u;
                        uint32_t a=lookup(p.key-step,p.material),b=lookup(p.key+step,p.material);
                        if(a==invalid||b==invalid)return zero;
                        return encode(field[i],field[a],field[b]);
                    };
                    packed[i][mode*2u]=derivative(false);
                    packed[i][mode*2u+1u]=derivative(true);
                }
            }
            gradients_=upload(packed);gradients_ready_=stats.gradients_active=true;
        }
        // Sparse one-level hierarchical surface detail. A triangular
        // bubble coefficient is zero on coarse-cell boundaries and is
        // estimated at the original surface's cell centroid. It corrects
        // reconstruction error without subdividing every chart or tracing
        // rays in the frame shader. It does not enter the coarse matrix.
        if(t.cfg.local_details&&t.cfg.physical_correction&&t.cfg.max_iterations){
            uint64_t spent=stats.refinement_rays+stats.correction_rays;
            uint64_t budget=t.cfg.refinement_ray_budget>spent?t.cfg.refinement_ray_budget-spent:0u;
            size_t cap=size_t(t.cfg.runtime_budget_mib)*1048576u;
            size_t free_bytes=cap>bytes_?cap-bytes_:0u;
            constexpr uint32_t samples=64u,batch=1024u,triangle_bit=1u<<29u;
            uint32_t limit=uint32_t(std::min({uint64_t(budget/samples),uint64_t(free_bytes/128u),uint64_t(65536u)}));
            // Explicit uint64 conversions avoid mixed integral initializer
            // list deduction on platforms where uint64_t is unsigned long.
            if(limit){
                struct Cell {uint32_t key,domain;V position,normal;double score;};
                std::vector<Cell> cells;
                cells.reserve(std::min<size_t>(size_t(n_)*2u,262144u));
                auto lookup=[&](uint32_t key,uint32_t domain){
                    uint32_t mask=uint32_t(t.table.size()-1u),h=hash(key,domain);
                    for(uint32_t k=0;k<t.stats.max_probe;++k){
                        auto e=t.table[(h+k)&mask];if(!e.z)break;
                        if(e.x==key&&e.y==domain)return e.z-1u;
                    }
                    return invalid;
                };
                std::vector<float4> solar(n_),emit(n_);
                stream_<<response_[0].copy_to(solar.data())<<response_[1].copy_to(emit.data())<<lcompute::synchronize();
                auto magnitude=[](const float4 &v){return std::max({std::abs(double(v.x)),std::abs(double(v.y)),std::abs(double(v.z))});};
                auto less=[](const Cell &a,const Cell &b){return a.score>b.score;};
                for(uint32_t i=0;i<n_;++i){
                    const auto &p=t.patches[i];const auto &m=t.material(p.material);
                    if(m.grid.w<=0.f||(p.key&16383u)==16383u||((p.key>>14u)&16383u)==16383u)continue;
                    uint32_t a=lookup(p.key+1u,p.material),b=lookup(p.key+(1u<<14u),p.material),
                        c=lookup(p.key+1u+(1u<<14u),p.material);
                    if(c==invalid)continue;
                    for(uint32_t side=0;side<2u;++side){
                        uint32_t j=side?b:a;if(j==invalid)continue;
                        const auto &q=t.patches[j],&r=t.patches[c];
                        double area=(p.area+q.area+r.area)/3.;
                        double contrast=std::max({magnitude(solar[i]-solar[j]),magnitude(solar[i]-solar[c]),
                            magnitude(emit[i]-emit[j]),magnitude(emit[i]-emit[c])});
                        double uncertainty=std::max({double(t.quality[i]),double(t.quality[j]),double(t.quality[c])});
                        double score=std::sqrt(area)*(.001+contrast+uncertainty*.05);
                        V point=(p.position_sum*(1./p.area)+q.position_sum*(1./q.area)+r.position_sum*(1./r.area))*(1./3.);
                        uint32_t axis=uint32_t(m.orientation.w);
                        double x=(double(p.key&16383u)+(side?1./3.:2./3.))/m.grid.w;
                        double y=(double((p.key>>14u)&16383u)+(side?2./3.:1./3.))/m.grid.w;
                        double coord[3]{point.x,point.y,point.z};
                        coord[(axis+1u)%3u]=double(m.grid[(axis+1u)%3u])+x;
                        coord[(axis+2u)%3u]=double(m.grid[(axis+2u)%3u])+y;
                        V normal=unit(p.normal_sum+q.normal_sum+r.normal_sum);
                        if(dot(normal,normal)<.5)continue;
                        Cell cell{p.key|(side?triangle_bit:0u),p.material,{coord[0],coord[1],coord[2]},normal,score};
                        // Keep a bounded priority heap rather than allocating
                        // one candidate for every fine surface triangle.
                        if(cells.size()<limit){
                            cells.push_back(cell);std::push_heap(cells.begin(),cells.end(),less);
                        }else if(score>cells.front().score){
                            std::pop_heap(cells.begin(),cells.end(),less);cells.back()=cell;
                            std::push_heap(cells.begin(),cells.end(),less);
                        }
                        ++stats.detail_candidates;
                    }
                }
                std::vector<float4>().swap(solar);std::vector<float4>().swap(emit);
                std::sort(cells.begin(),cells.end(),[](auto a,auto b){
                    return a.domain==b.domain?a.key<b.key:a.domain<b.domain;
                });
                if(!cells.empty()){
                    auto positions=alloc<float4>(batch),normals=alloc<float4>(batch);
                    auto meta=alloc<uint4>(batch);
                    auto out_s=alloc<float4>(batch),out_e=alloc<float4>(batch);
                    auto counts=alloc<uint4>(batch);
                    auto refine=gpu_.compile<1>([&](){
                        UInt index=dispatch_id().x;
                        UInt4 info=meta->read(index);
                        Float4 origin=lo_;
                        Float3 p=positions->read(index).xyz()+origin.xyz(),n=normals->read(index).xyz();
                        auto mapped=receiver(p,n,info.y);
                        Float3 s=lcompute::make_float3(0.f),e=lcompute::make_float3(0.f);
                        Float se_s=0.f,se_e=0.f;UInt rays=0u,shadows=0u;
                        Float4 grid=basis_meta_->read(info.y*2u),orientation=basis_meta_->read(info.y*2u+1u);
                        Float3 displacement=(mapped.position-p)*grid.w;
                        Float du=displacement.y,dv=displacement.z;
                        if_(orientation.w==1.f,[&]{du=displacement.z;dv=displacement.x;});
                        if_(orientation.w==2.f,[&]{du=displacement.x;dv=displacement.y;});
                        if_(mapped.mapped&(abs(du)<.02f)&(abs(dv)<.02f)&(dot(n,mapped.normal)>.9f),[&]{
                            p=mapped.position;n=mapped.normal;
                            auto base=sample_nodal(p,n,info.y,lcompute::make_float3(1.f));
                            if_(base.weight>.99999f,[&]{
                                Float3 axis=lcompute::make_float3(0.f,1.f,0.f);
                                if_(abs(n.y)>.9f,[&]{axis=lcompute::make_float3(1.f,0.f,0.f);});
                                Float3 tangent=normalize(cross(axis,n)),bitangent=cross(n,tangent);
                                Float3 o=p-origin.xyz()+n*(epsilon_*3.f);
                                UInt seed=random_bits(info.x^random_bits(info.y+0x9fe0c71bu));
                                Float phase=random(seed);
                                Float3 rho=material_rho(info.y);
                                for(auto j:lcompute::dynamic_range(samples)){
                                    Float u=(cast<float>(j)+.5f)/float(samples);
                                    Float a=(cast<float>(j)+.5f)*.6180339887498949f+phase;
                                    Float phi=2.f*float(pi)*(a-floor(a));
                                    Float3 d=normalize(tangent*(sqrt(u)*cos(phi))+bitangent*(sqrt(u)*sin(phi))+n*sqrt(1.f-u));
                                    auto hit=trace(o,d,trace_distance_,0u,lcompute::make_float3(0.f),false);rays+=1u;
                                    Float3 rs=lcompute::make_float3(0.f),re=lcompute::make_float3(0.f);
                                    if_(hit.hit,[&]{
                                        Float3 q=o+d*hit.t+origin.xyz();
                                        auto cached=sample_nodal(q,hit.normal,hit.material,lcompute::make_float3(1.f));
                                        Float light=0.f;
                                        for(auto k:lcompute::dynamic_range(4u)){
                                            Float3 wi=solar_params_->read(k*4u+2u).xyz();
                                            Float cosine=dot(hit.normal,wi);
                                            if_(cosine>1.e-4f,[&]{
                                                shadows+=1u;
                                                auto blocker=trace(q-origin.xyz()+hit.normal*(epsilon_*3.f),wi,
                                                    trace_distance_,0u,lcompute::make_float3(0.f),false,true);
                                                if_(!blocker.hit,[&]{light+=cosine*float(.25/pi);});
                                            });
                                        }
                                        rs=rho*(cached.solar+material_rho(hit.material)*light);
                                        re=rho*(cached.emissive+material_emission(hit.material));
                                    });
                                    s+=rs;e+=re;se_s+=dot(rs,rs);se_e+=dot(re,re);
                                }
                                s/=float(samples);e/=float(samples);
                                se_s=max(0.f,se_s/float(samples)-dot(s,s))/float(samples-1u);
                                se_e=max(0.f,se_e/float(samples)-dot(e,e))/float(samples-1u);
                                s-=base.solar;e-=base.emissive;
                            });
                        });
                        out_s->write(index,lcompute::make_float4(s,se_s));out_e->write(index,lcompute::make_float4(e,se_e));
                        counts->write(index,lcompute::make_uint4(rays,shadows,0u,0u));
                    });
                    std::vector<float4> pos(batch),nor(batch),ss(batch),ee(batch),ds,de;
                    std::vector<uint4> metadata(batch),ray_counts(batch),keys;
                    double error=0.;
                    for(uint32_t start=0;start<cells.size();start+=batch){
                        uint32_t size=std::min(batch,uint32_t(cells.size()-start));
                        for(uint32_t i=0;i<size;++i){
                            auto &c=cells[start+i];pos[i]=vec4(c.position);nor[i]=vec4(c.normal);
                            metadata[i]=make_uint4(c.key,c.domain,0u,0u);
                        }
                        stream_<<positions.copy_from(pos.data())<<normals.copy_from(nor.data())<<meta.copy_from(metadata.data())
                            <<refine().dispatch(size)<<out_s.copy_to(ss.data())<<out_e.copy_to(ee.data())
                            <<counts.copy_to(ray_counts.data())<<lcompute::synchronize();
                        for(uint32_t i=0;i<size;++i){
                            stats.detail_rays+=ray_counts[i].x;stats.detail_shadow_rays+=ray_counts[i].y;
                            if(!ray_counts[i].x)continue;
                            auto shrink=[](float4 v){
                                double e=double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z;
                                if(!std::isfinite(e)||!std::isfinite(v.w)||e<=std::max(0.,double(v.w)))return make_float4(0.f);
                                float weight=float(.8*e/(e+std::max(0.,double(v.w))));
                                return make_float4(v.x*weight,v.y*weight,v.z*weight,0.f);
                            };
                            auto a=shrink(ss[i]),b=shrink(ee[i]);
                            if(magnitude(a)+magnitude(b)<1.e-6)continue;
                            error+=magnitude(a)*magnitude(a)+magnitude(b)*magnitude(b);
                            keys.push_back(metadata[i]);ds.push_back(a);de.push_back(b);
                        }
                    }
                    refine=decltype(refine){};
                    release(positions);release(normals);release(meta);release(out_s);release(out_e);release(counts);
                    if(!keys.empty()){
                        uint32_t size=1u;while(size<keys.size()*2u)size*=2u;
                        std::vector<uint4> table(size,make_uint4(0u));
                        for(uint32_t i=0;i<keys.size();++i){
                            auto k=keys[i];uint32_t p=hash(k.x,k.y)&(size-1u),probes=1u;
                            while(table[p].z){p=(p+1u)&(size-1u);++probes;}
                            table[p]=make_uint4(k.x,k.y,i+1u,0u);
                            detail_probe_=std::max(detail_probe_,probes+1u);
                        }
                        detail_mask_=size-1u;detail_table_=upload(table);detail_solar_=upload(ds);detail_emission_=upload(de);
                        details_ready_=true;stats.detail_cells=keys.size();stats.detail_rms=std::sqrt(error/(2.*keys.size()));
                    }
                }
            }
        }
        // Construction hemisphere budget excludes separately counted
        // shadow rays and exact surface correspondence queries.
        if(stats.refinement_rays+stats.correction_rays+stats.detail_rays>t.cfg.refinement_ray_budget)
            throw std::runtime_error("GST construction hemisphere budget exceeded");
        for(uint32_t mode=0;mode<2u;++mode){
            std::vector<float4> checked(n_);
            stream_<<response_[mode].copy_to(checked.data())<<lcompute::synchronize();
            for(auto v:checked)for(uint32_t c=0;c<3u;++c)
                if(!std::isfinite(v[c])||v[c]<0.f)throw std::runtime_error("GST nonfinite/negative corrected field");
        }
        // Every basis node participated in the same transport solve.
        std::fprintf(stderr,"GST: %u native basis nodes, %llu nodes with sampling/compression warning\n",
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
                std::array<Float3,3> sv{lcompute::make_float3(0.f),lcompute::make_float3(0.f),lcompute::make_float3(0.f)};
                std::array<Float3,3> ev{lcompute::make_float3(0.f),lcompute::make_float3(0.f),lcompute::make_float3(0.f)};
                std::array<UInt4,3> grad{lcompute::make_uint4(0x007f7f7fu),lcompute::make_uint4(0x007f7f7fu),lcompute::make_uint4(0x007f7f7fu)};
                auto add=[&](UInt key,Float w,uint32_t slot){
                    if_(w>1.e-7f,[&]{
                        UInt4 entry=lookup_cell(key,domain);
                        if_(entry.z!=0u,[&]{
                            UInt patch=entry.z-1u;
                            sv[slot]=response_[0]->read(patch).xyz();
                            ev[slot]=response_[1]->read(patch).xyz();
                            solar+=sv[slot]*w;emissive+=ev[slot]*w;
                            if(gradients_ready_)grad[slot]=gradients_->read(patch);
                            missing+=node_quality_->read(patch)*w;
                            if(read_residual)res+=residual_->read(patch)*w;
                            total+=w;
                        }).else_([&]{missing+=w;});
                    });
                };
                add(k0,w0,0u);add(k1,w1,1u);add(k2,w2,2u);
                if(gradients_ready_){
                    // Cubic triangular Bernstein reconstruction. Edge
                    // controls are derived from limited nodal slopes.
                    // Clamp to the available nodal range to avoid ringing.
                    if_((total>.99999f)&(grid.w>0.f),[&]{
                        std::array<Float,3> weights{w0,w1,w2};
                        std::array<UInt,3> keys{k0,k1,k2};
                        auto decode=[](UInt bits,Float3 value){
                            return value*lcompute::make_float3(
                                (cast<float>(bits&255u)-127.f)/63.5f,
                                (cast<float>((bits>>8u)&255u)-127.f)/63.5f,
                                (cast<float>((bits>>16u)&255u)-127.f)/63.5f);
                        };
                        auto reconstruct=[&](const std::array<Float3,3> &values,uint32_t mode,Float3 linear){
                            Float3 result=linear,interior=lcompute::make_float3(0.f);
                            Float3 low=lcompute::make_float3(1.e30f),high=lcompute::make_float3(0.f);
                            for(uint32_t i=0;i<3u;++i){
                                if_(weights[i]>1.e-7f,[&]{low=min(low,values[i]);high=max(high,values[i]);});
                                Float3 dx=decode(grad[i][mode*2u],values[i]);
                                Float3 dy=decode(grad[i][mode*2u+1u],values[i]);
                                for(uint32_t j=0;j<3u;++j)if(i!=j){
                                    Float x=cast<float>(keys[j]&16383u)-cast<float>(keys[i]&16383u);
                                    Float y=cast<float>((keys[j]>>14u)&16383u)-cast<float>((keys[i]>>14u)&16383u);
                                    Float3 delta=dx*x+dy*y-(values[j]-values[i]);
                                    result+=delta*(weights[i]*weights[i]*weights[j]);
                                    interior+=delta;
                                }
                            }
                            result+=interior*(weights[0]*weights[1]*weights[2]/3.f);
                            return clamp(result,low,high);
                        };
                        solar=reconstruct(sv,0u,solar);
                        emissive=reconstruct(ev,1u,emissive);
                    });
                }
                if(details_ready_){
                    // Local hierarchical bubble: continuous at every coarse
                    // triangle boundary and zero for unrefined cells.
                    Float bubble=27.f*w0*w1*w2;
                    if_((bubble>1.e-7f)&(total>.99999f),[&]{
                        UInt key=k0;if_(v>u,[&]{key|=1u<<29u;});
                        UInt h=key^(domain*0x9e3779b9u);h^=h>>16u;h*=0x7feb352du;
                        h^=h>>15u;h*=0x846ca68bu;h^=h>>16u;
                        for(auto k:lcompute::dynamic_range(detail_probe_)){
                            UInt4 e=detail_table_->read((h+k)&detail_mask_);
                            if_(e.z==0u,[&]{break_();});
                            if_((e.x==key)&(e.y==domain),[&]{
                                solar=max(solar+detail_solar_->read(e.z-1u).xyz()*bubble,lcompute::make_float3(0.f));
                                emissive=max(emissive+detail_emission_->read(e.z-1u).xyz()*bubble,lcompute::make_float3(0.f));
                                break_();
                            });
                        }
                    });
                }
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
    // Validation-only final gather. Re-evaluate the receiver's actual
    // hemisphere, bypassing its interpolated response. At secondary hits
    // use exact source visibility and the cached higher-bounce field.
    lcompute::Float3 gather_indirect(lcompute::Float3 p,lcompute::Float3 n,
            lcompute::UInt domain,lcompute::Float3 sun,uint32_t samples=128u) const {
        using namespace lcompute;
        Float3 sum=lcompute::make_float3(0.f);
        Float3 axis=lcompute::make_float3(0.f,1.f,0.f);
        if_(abs(n.y)>.9f,[&]{axis=lcompute::make_float3(1.f,0.f,0.f);});
        Float3 tangent=normalize(cross(axis,n)),bitangent=cross(n,tangent);
        Float4 origin=lo_;
        Float3 o=p-origin.xyz()+n*(epsilon_*3.f);
        for(auto j:lcompute::dynamic_range(samples)){
            Float u=(cast<float>(j)+.5f)/float(samples);
            Float a=(cast<float>(j)+.5f)*.6180339887498949f;
            Float phi=2.f*float(pi)*(a-floor(a));
            Float3 d=normalize(tangent*(sqrt(u)*cos(phi))+bitangent*(sqrt(u)*sin(phi))+n*sqrt(1.f-u));
            auto h=trace(o,d,trace_distance_,0u,lcompute::make_float3(0.f),false);
            if_(h.hit,[&]{
                Float3 q=o+d*h.t+origin.xyz();
                sum+=material_emission(h.material)+direct(q,h.normal,h.normal,h.material,sun,false)
                    +sample_nodal(q,h.normal,h.material,sun).indirect;
            });
        }
        return material_rho(domain)*sum/float(samples);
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
        Float3 local=eye-origin.xyz();
        auto h=trace(local,d,1.e30f,0u,lcompute::make_float3(0.f),false);
        Float3 point=eye;
        if_(h.hit,[&]{point=(local+d*h.t)+origin.xyz();});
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
                if_(cosine>1.e-4f,[&]{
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
        if(exact_visibility_&&solar_cache_available_){
            Float4 origin=lo_,center=shadow_center_;
            Float3 o=p-origin.xyz()+n*(epsilon_*3.f);
            Float3 q=o-(center.xyz()-origin.xyz());
            Float3 u=solar_params_->read(k*4u).xyz(),v=solar_params_->read(k*4u+1u).xyz();
            Float3 d=solar_params_->read(k*4u+2u).xyz();
            Float4 rect=solar_params_->read(k*4u+3u);
            Float x=(dot(q,u)-rect.x)*rect.z*float(solar_tiles_)/float(shadow_size_);
            Float y=(dot(q,v)-rect.y)*rect.w*float(solar_tiles_)/float(shadow_size_);
            Float z=dot(q,d);
            Float guard=std::max(epsilon_*4.f,trace_distance_*1.e-6f);
            if_((x>=0.f)&(y>=0.f)&(x<float(solar_tiles_))&(y<float(solar_tiles_)),[&]{
                UInt index=k*solar_tiles_*solar_tiles_+cast<uint32_t>(y)*solar_tiles_+cast<uint32_t>(x);
                UInt4 e=solar_beams_->read(index);
                Float fx=x-floor(x),fy=y-floor(y);
                for(auto depth:lcompute::dynamic_range(solar_subdivision_)){
                    if_(e.w!=beam_branch,[&]{break_();});
                    // Descend only when neither conservative bound resolves
                    // the ray. The complete leaf remains strictly bounded.
                    if_((z>as<float>(e.y)+guard)|(z+guard<as<float>(e.x)),[&]{break_();});
                    fx*=2.f;fy*=2.f;
                    UInt cx=cast<uint32_t>(fx),cy=cast<uint32_t>(fy);
                    e=solar_beams_->read(e.z+cx+cy*2u);
                    fx-=cast<float>(cx);fy-=cast<float>(cy);
                }
                if_(z>as<float>(e.y)+guard,[&]{resolved=true;visible=true;})
                .else_([&]{
                    if_(z+guard<as<float>(e.x),[&]{resolved=true;visible=false;})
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
        Float vis=0.f;
        Float4 origin=lo_;
        if(exact_visibility_){
            for(auto k:lcompute::dynamic_range(4u)){
                Float3 direction=solar_params_->read(k*4u+2u).xyz();
                if_(dot(normal,direction)>1.e-4f,[&]{
                    Bool resolved=false,visible=false;
                    if(realtime){
                        auto beam=beam_visibility(p,normal,k);
                        resolved=beam.resolved;visible=beam.visible;
                    }
                    // An overflow, incomplete list or ambiguous depth is
                    // never a filtered shadow lookup. Use exactly the same
                    // original-triangle visibility as the reference.
                    if_(!resolved,[&]{
                        auto h=trace(p-origin.xyz()+normal*(epsilon_*3.f),direction,
                            trace_distance_,0u,lcompute::make_float3(0.f),false,true);
                        visible=!h.hit;
                    });
                    if_(visible,[&]{
                        if(cosine_weighted)vis+=.25f*max(0.f,dot(shading,direction));
                        else vis+=.25f;
                    });
                });
            }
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
