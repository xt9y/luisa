#pragma once
#include "sources/scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gst_chart {
using V=std::array<double,3>;
inline V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline V unit(V a){double s=1./std::sqrt(std::max(dot(a,a),1.e-300));return {a[0]*s,a[1]*s,a[2]*s};}
inline void partition(scene::Mesh &m){
    constexpr uint32_t none=UINT32_MAX;
    size_t nv=m.positions.size()/3u;
    if(nv>=none)throw std::runtime_error("GST chart vertex address overflow");
    if(m.indices.empty()){m.indices.resize(nv);std::iota(m.indices.begin(),m.indices.end(),0u);}
    const size_t nt=m.indices.size()/3u;
    if(nt>=none||!nt)throw std::runtime_error("GST invalid chart triangle count");
    auto point=[&](uint32_t i)->V{return {m.positions[3ull*i],m.positions[3ull*i+1],m.positions[3ull*i+2]};};
    std::vector<uint32_t> order(nv),weld(nv);
    std::iota(order.begin(),order.end(),0u);
    std::sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){
        V x=point(a),y=point(b);return x==y?a<b:x<y;
    });
    V lo=point(order.front()),hi=lo;
    uint32_t last=order.front();
    for(uint32_t i:order){
        V p=point(i);
        if(p!=point(last))last=i;
        weld[i]=last;
        for(int a=0;a<3;++a){lo[a]=std::min(lo[a],p[a]);hi[a]=std::max(hi[a],p[a]);}
    }
    std::vector<uint32_t>().swap(order);
    const double tolerance=std::max(1.e-6,std::sqrt(dot(sub(hi,lo),sub(hi,lo)))*.008);
    struct Edge{uint32_t a,b,t,side;};
    std::vector<Edge> edges;edges.reserve(nt*3u);
    std::vector<std::array<float,3>> normals(nt);
    std::vector<std::array<uint32_t,3>> adjacent(nt,{none,none,none});
    for(uint32_t t=0;t<nt;++t){
        const uint32_t *p=m.indices.data()+3ull*t;
        if(p[0]>=nv||p[1]>=nv||p[2]>=nv)throw std::runtime_error("GST chart invalid index");
        V n=unit(cross(sub(point(p[1]),point(p[0])),sub(point(p[2]),point(p[0]))));
        normals[t]={float(n[0]),float(n[1]),float(n[2])};
        for(uint32_t j=0;j<3;++j){
            uint32_t a=weld[p[j]],b=weld[p[(j+1)%3]];
            if(a!=b){if(a>b)std::swap(a,b);edges.push_back({a,b,t,j});}
        }
    }
    std::vector<uint32_t>().swap(weld);
    std::sort(edges.begin(),edges.end(),[](const Edge &a,const Edge &b){
        if(a.a!=b.a)return a.a<b.a;if(a.b!=b.b)return a.b<b.b;return a.t<b.t;
    });
    for(size_t i=0;i<edges.size();){
        size_t j=i+1;
        while(j<edges.size()&&edges[j].a==edges[i].a&&edges[j].b==edges[i].b)++j;
        // Ambiguous/nonmanifold edges do not merge unrelated surface sheets.
        if(j-i==2&&edges[i].t!=edges[i+1].t){
            auto a=edges[i],b=edges[i+1];
            adjacent[a.t][a.side]=b.t;adjacent[b.t][b.side]=a.t;
        }
        i=j;
    }
    std::vector<Edge>().swap(edges);
    std::vector<uint32_t> chart(nt,none),queue;
    uint32_t charts=0;
    for(uint32_t seed=0;seed<nt;++seed){
        if(chart[seed]!=none)continue;
        if(charts>=0x00ffffffu)throw std::runtime_error("GST too many chart identities");
        uint32_t id=charts++;
        const auto &sn=normals[seed];V n{sn[0],sn[1],sn[2]};
        V origin=point(m.indices[3ull*seed]);
        queue.clear();queue.push_back(seed);chart[seed]=id;
        for(size_t head=0;head<queue.size();++head){
            uint32_t t=queue[head];
            for(uint32_t k:adjacent[t]){
                if(k==none||chart[k]!=none)continue;
                const auto &kn=normals[k];V nn{kn[0],kn[1],kn[2]};
                if(std::abs(dot(n,nn))<.94)continue;
                bool close=true;
                for(uint32_t j=0;j<3;++j){
                    if(std::abs(dot(sub(point(m.indices[3ull*k+j]),origin),n))>tolerance){close=false;break;}
                }
                if(!close)continue;
                chart[k]=id;queue.push_back(k);
            }
        }
    }
    std::vector<std::array<uint32_t,3>>().swap(adjacent);
    std::vector<std::array<float,3>>().swap(normals);
    m.surface_charts.assign(nv,none);
    // Duplicate only vertices shared by different charts. All attributes,
    // including texture UV and imported normals, survive unchanged.
    std::unordered_map<uint64_t,uint32_t> duplicates;
    auto copy_vertex=[](std::vector<float> &v,uint32_t i,uint32_t width){
        if(v.empty())return;
        std::array<float,4> data{};
        for(uint32_t j=0;j<width;++j)data[j]=v[size_t(i)*width+j];
        v.insert(v.end(),data.begin(),data.begin()+width);
    };
    const uint32_t color_width=m.colors.empty()?0u:uint32_t(m.colors.size()/nv);
    if(color_width>4u)throw std::runtime_error("GST unsupported color attribute");
    for(uint32_t t=0;t<nt;++t)for(uint32_t j=0;j<3;++j){
        auto &i=m.indices[3ull*t+j];uint32_t id=chart[t];
        if(m.surface_charts[i]==none){m.surface_charts[i]=id;continue;}
        if(m.surface_charts[i]==id)continue;
        uint64_t key=(uint64_t(i)<<32)|id;
        auto found=duplicates.find(key);
        if(found!=duplicates.end()){i=found->second;continue;}
        uint32_t next=uint32_t(m.surface_charts.size());
        if(next>=none-1u)throw std::runtime_error("GST chart vertex overflow");
        copy_vertex(m.positions,i,3);copy_vertex(m.normals,i,3);copy_vertex(m.uvs,i,2);
        if(color_width)copy_vertex(m.colors,i,color_width);
        m.surface_charts.push_back(id);duplicates.emplace(key,next);i=next;
    }
    for(auto &id:m.surface_charts)if(id==none)id=0;
    m.chart_count=charts;
}
inline void prepare(scene::Data &data){
    for(auto &m:data.meshes)partition(m);
    uint64_t base=0;
    for(auto &i:data.instances){
        i.domain_base=uint32_t(base);
        base+=data.meshes.at(i.mesh_id).chart_count;
        if(base>=UINT32_MAX)throw std::runtime_error("GST chart domain overflow");
    }
}
}
