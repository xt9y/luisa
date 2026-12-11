#pragma once
#include <array>
#include <map>
#include <tuple>
#include <vector>

// Offline exact spatial partition. The original source surface is clipped at
// cell boundaries, never simplified. Contained meshes retain shared geometry.
// Crossing triangles are baked into bounded per-cell/material batches.
namespace basic_chunks {
using namespace nanite_detail;
using Cell = std::array<int64_t,3>;
using Vertex = std::array<double,8>; // world xyz, normal xyz, uv
inline int64_t coordinate(double p, double size) {
    const double v = std::floor(p / size);
    require(std::isfinite(v) && std::abs(v) <= 1073741824.,
            "Basic chunk coordinate out of range");
    return static_cast<int64_t>(v);
}
inline Cell cell_at(double x, double y, double z, double size) {
    return {coordinate(x,size),coordinate(y,size),coordinate(z,size)};
}
inline bool in_radius(Cell cell, Cell center, uint32_t radius) {
    const int64_t r = radius;
    const int64_t dx = cell[0]-center[0], dy = cell[1]-center[1], dz = cell[2]-center[2];
    if (std::abs(dx)>r || std::abs(dy)>r || std::abs(dz)>r) return false;
    return dx*dx+dy*dy+dz*dz <= r*r;
}
inline void clip(std::vector<Vertex> &poly, unsigned axis, double plane, bool lower) {
    if (poly.empty()) return;
    std::vector<Vertex> out;
    out.reserve(poly.size()+1u);
    auto inside = [&](const Vertex &p) { return lower ? p[axis]>=plane : p[axis]<=plane; };
    Vertex a = poly.back();
    bool ai = inside(a);
    for (const auto &b : poly) {
        const bool bi = inside(b);
        if (ai != bi) {
            const double t = (plane-a[axis])/(b[axis]-a[axis]);
            Vertex v{};
            for (unsigned k=0;k<v.size();++k) v[k]=a[k]+(b[k]-a[k])*t;
            v[axis]=plane;
            out.push_back(v);
        }
        if (bi) out.push_back(b);
        a=b; ai=bi;
    }
    poly.swap(out);
}
inline bool area(const Vertex &a,const Vertex &b,const Vertex &c) {
    const double ux=b[0]-a[0],uy=b[1]-a[1],uz=b[2]-a[2];
    const double vx=c[0]-a[0],vy=c[1]-a[1],vz=c[2]-a[2];
    return uy*vz-uz*vy != 0. || uz*vx-ux*vz != 0. || ux*vy-uy*vx != 0.;
}

class Cooker {
    using Key = std::tuple<Cell,uint,uint>;
    struct Batch {
        std::vector<float> positions, normals, uvs;
        std::array<float,4> color{};
    };
    nanite_scene *target;
    double size;
    std::function<void()> drain, checkpoint;
    std::map<Key,Batch> batches;
    const std::set<Cell> *wanted{};
    std::vector<Asset> raw_assets;
    std::vector<uint> compiled;
    size_t pending_vertices{};
    bool accepts(const Cell &c) const { return !wanted || wanted->count(c)!=0; }
    const Asset &source_asset(uint id) const {
        return wanted ? raw_assets.at(id) : target->data->assets.at(id);
    }
    uint compile_raw(uint id) {
        if(!wanted)return id;
        if(compiled.at(id)!=INVALID)return compiled[id];
        const auto &a=raw_assets.at(id);
        nanite_mesh m{};
        m.vertex_count=a.root_positions.size()/3u;
        m.positions=a.root_positions.data();
        m.index_count=a.root_indices.size();m.indices=a.root_indices.data();
        m.normals=a.root_has_normals?a.root_normals.data():nullptr;
        m.uvs=a.root_has_uvs?a.root_uvs.data():nullptr;
        m.material_id=a.material;m.double_sided=a.double_sided;
        m.base_color[0]=a.color.x;m.base_color[1]=a.color.y;m.base_color[2]=a.color.z;m.base_color[3]=a.color.w;
        const uint result=nanite_add_mesh(target,&m);
        require(result!=INVALID,nanite_error());
        auto &b=target->data->assets[result];
        std::vector<float>().swap(b.root_positions);std::vector<float>().swap(b.root_normals);
        std::vector<float>().swap(b.root_uvs);std::vector<uint>().swap(b.root_indices);
        if(drain)drain();
        return compiled[id]=result;
    }
    uint cell_id(const Cell &cell) {
        auto &s=*target->data;
        auto found=s.spatial_chunks.find(cell);
        if(found!=s.spatial_chunks.end())return found->second;
        uint id=narrow(s.chunks.size());
        s.chunks.emplace_back();
        s.spatial_chunks.emplace(cell,id);
        return id;
    }
    void emit(const Key &key, Batch &b) {
        if(b.positions.empty())return;
        if(checkpoint)checkpoint();
        const auto &[cell,material,flags]=key;
        // Restore exact indexing after clipping. Identical position/normal/
        // UV tuples share a vertex; no quantization or simplification.
        const size_t input_vertices=b.positions.size()/3u;
        std::vector<uint> remap(input_vertices),indices(input_vertices);
        std::array<nanite_meshopt_Stream,3> streams{};
        size_t stream_count=0u;
        streams[stream_count++]={b.positions.data(),3u*sizeof(float),3u*sizeof(float)};
        if(!b.normals.empty())streams[stream_count++]={b.normals.data(),3u*sizeof(float),3u*sizeof(float)};
        if(!b.uvs.empty())streams[stream_count++]={b.uvs.data(),2u*sizeof(float),2u*sizeof(float)};
        const size_t unique=nanite_meshopt_generateVertexRemapMulti(remap.data(),
            static_cast<const uint*>(nullptr),input_vertices,input_vertices,streams.data(),stream_count);
        nanite_meshopt_remapIndexBuffer(indices.data(),static_cast<const uint*>(nullptr),input_vertices,remap.data());
        auto weld=[&](std::vector<float> &v,size_t stride) {
            if(v.empty())return;
            std::vector<float> compact(unique*stride);
            nanite_meshopt_remapVertexBuffer(compact.data(),v.data(),input_vertices,stride*sizeof(float),remap.data());
            v=std::move(compact);
        };
        weld(b.positions,3u);weld(b.normals,3u);weld(b.uvs,2u);
        nanite_mesh mesh{};
        mesh.vertex_count=unique;
        mesh.index_count=indices.size();
        mesh.indices=indices.data();
        mesh.positions=b.positions.data();
        mesh.normals=b.normals.empty()?nullptr:b.normals.data();
        mesh.uvs=b.uvs.empty()?nullptr:b.uvs.data();
        mesh.material_id=material;
        mesh.double_sided=flags&1u;
        std::copy(b.color.begin(),b.color.end(),mesh.base_color);
        target->data->basic_lock_cell=float(size);
        const uint id=nanite_add_mesh(target,&mesh);
        target->data->basic_lock_cell=0.f;
        if(id==INVALID)throw std::runtime_error(nanite_error());
        // Baked chunks are terminal placements, never input to another bake.
        auto &asset=target->data->assets[id];
        std::vector<float>().swap(asset.root_positions);
        std::vector<float>().swap(asset.root_normals);
        std::vector<float>().swap(asset.root_uvs);
        std::vector<uint>().swap(asset.root_indices);
        if(drain)drain();
        const float matrix[16]={1,0,0,0,0,1,0,0,0,0,1,0,
            float(cell[0]*size),float(cell[1]*size),float(cell[2]*size),1};
        insert_chunk_instance(*target->data,cell_id(cell),id,matrix);
        pending_vertices-=input_vertices;
        b=Batch{};
    }
    void append(const Key &key,const std::array<float,4> &color,
                const Vertex &a,const Vertex &b,const Vertex &c) {
        if(!area(a,b,c))return;
        auto &batch=batches[key];
        batch.color=color;
        const auto &[cell,material,flags]=key;
        (void)material;
        for(const auto *p:{&a,&b,&c}) {
            for(unsigned k=0;k<3;++k)
                batch.positions.push_back(float((*p)[k]-cell[k]*size));
            if(flags&2u) {
                for(unsigned k=3;k<6;++k)batch.normals.push_back(float((*p)[k]));
            }
            if(flags&4u) {
                batch.uvs.push_back(float((*p)[6]));batch.uvs.push_back(float((*p)[7]));
            }
        }
        pending_vertices+=3u;
        if(batch.positions.size()/3u>=16384u) {
            emit(key,batch);
            batches.erase(key);
        }
        if(pending_vertices>=524288u)flush();
    }
public:
    Cooker(nanite_scene *s,float cell_size,std::function<void()> flush_pages,
           std::function<void()> check_progress,const std::set<Cell> *cells=nullptr)
        :target(s),size(cell_size),drain(std::move(flush_pages)),
         checkpoint(std::move(check_progress)),wanted(cells) {
        require(std::isfinite(size)&&size>0.,"Invalid basic chunk size");
        target->data->spatial_chunk_size=cell_size;
        target->data->basic_hierarchy_cook=true;
    }
    // Keep source triangles unclustered until a contained instance needs
    // them. Large terrain is clipped before any cluster construction.
    uint receive(scene::Mesh &&m,const scene::Material &material,uint material_id) {
        require(wanted!=nullptr,"Raw sources require a regional cooker");
        Asset a;
        a.material=material_id;a.double_sided=m.double_sided;
        a.color=f4(material.base_color[0],material.base_color[1],material.base_color[2],material.base_color[3]);
        a.root_positions=std::move(m.positions);a.root_indices=std::move(m.indices);
        a.root_normals=std::move(m.normals);a.root_uvs=std::move(m.uvs);
        a.root_has_normals=!a.root_normals.empty();a.root_has_uvs=!a.root_uvs.empty();
        require(!a.root_positions.empty()&&a.root_positions.size()%3u==0u,"Invalid raw mesh");
        if(a.root_indices.empty()) {
            a.root_indices.resize(a.root_positions.size()/3u);
            std::iota(a.root_indices.begin(),a.root_indices.end(),0u);
        }
        require(a.root_indices.size()%3u==0u&&
            *std::max_element(a.root_indices.begin(),a.root_indices.end())<a.root_positions.size()/3u,
            "Invalid raw triangles");
        require(!a.root_has_normals||a.root_normals.size()==a.root_positions.size(),"Invalid raw normals");
        require(!a.root_has_uvs||a.root_uvs.size()/2u==a.root_positions.size()/3u,"Invalid raw UVs");
        for(size_t i=0;i<a.root_positions.size();i+=3u) {
            const auto p=luisa::make_float3(a.root_positions[i],a.root_positions[i+1],a.root_positions[i+2]);
            a.bounds_min=luisa::make_float3(std::min(a.bounds_min.x,p.x),std::min(a.bounds_min.y,p.y),std::min(a.bounds_min.z,p.z));
            a.bounds_max=luisa::make_float3(std::max(a.bounds_max.x,p.x),std::max(a.bounds_max.y,p.y),std::max(a.bounds_max.z,p.z));
        }
        a.bounds_center=(a.bounds_min+a.bounds_max)*.5f;
        a.bounds_extent=(a.bounds_max-a.bounds_min)*.5f;
        const uint id=narrow(raw_assets.size());
        raw_assets.push_back(std::move(a));compiled.push_back(INVALID);
        return id;
    }
    void flush() {
        for(auto &[key,b]:batches)emit(key,b);
        batches.clear();
        require(pending_vertices==0u,"Basic chunk batch accounting mismatch");
    }
    void add(uint mesh_id,const std::array<float,12> &transform) {
        auto &s=*target->data;
        float matrix[16];row_transform_to_column_major(transform,matrix);
        float3 lo,hi;
        transformed_bounds(source_asset(mesh_id),matrix,lo,hi);
        const Cell first=cell_at(lo.x,lo.y,lo.z,size),last=cell_at(hi.x,hi.y,hi.z,size);
        if(first==last) {
            if(accepts(first)) {
                const uint id=compile_raw(mesh_id);
                insert_chunk_instance(s,cell_id(first),id,matrix);
            }
            return;
        }
        // Repeated foliage/props should not become unique triangle soup
        // merely because they cross a cell boundary. Keep small prototypes
        // shared and index the same placement in each intersected cell.
        // The basic rasterizer clips fragments to the active cell sphere.
        // Large terrain/lakes still take the exact per-cell clipping path.
        if(double(hi.x)-lo.x<=2.*size &&
           double(hi.y)-lo.y<=2.*size &&
           double(hi.z)-lo.z<=2.*size) {
            uint id=INVALID;
            auto place=[&](const Cell &c) {
                if(id==INVALID)id=compile_raw(mesh_id);
                insert_chunk_instance(s,cell_id(c),id,matrix);
            };
            // Same rule for a sparse whole-world cook or a local cache
            // miss. Never expand small crossing meshes into triangle soup.
            for(int64_t x=first[0];x<=last[0];++x)
                for(int64_t y=first[1];y<=last[1];++y)
                    for(int64_t z=first[2];z<=last[2];++z) {
                        Cell c{x,y,z};
                        if(accepts(c))place(c);
                    }
            return;
        }
        // Copy metadata only. Reacquire the source asset before each triangle
        // because flushing a batch may grow the asset vector.
        if(wanted) {
            bool hit=false;
            for(const auto &c:*wanted) if(c[0]>=first[0]&&c[0]<=last[0]&&
                c[1]>=first[1]&&c[1]<=last[1]&&c[2]>=first[2]&&c[2]<=last[2]) {hit=true;break;}
            if(!hit)return;
        }
        const auto &source=source_asset(mesh_id);
        const size_t count=source.root_indices.size();
        require(count>0u&&count%3u==0u,"Missing original source triangles for cell split");
        const uint material=source.material;
        float normal_matrix[9]{};
        const bool normals=source.root_has_normals &&
            inverse_transpose_normal_matrix(transform,normal_matrix);
        const bool uvs=source.root_has_uvs;
        const uint flags=(source.double_sided?1u:0u)|(normals?2u:0u)|(uvs?4u:0u);
        const std::array<float,4> color{source.color.x,source.color.y,source.color.z,source.color.w};
        for(size_t t=0;t<count;t+=3u) {
            if(checkpoint&&(t%3072u)==0u)checkpoint();
            std::array<Vertex,3> tri{};
            {
                const auto &a=source_asset(mesh_id);
                for(unsigned j=0;j<3;++j) {
                    const uint id=a.root_indices[t+j];
                    const float *p=a.root_positions.data()+size_t(id)*3u;
                    auto &v=tri[j];
                    for(unsigned k=0;k<3;++k)
                        v[k]=double(transform[k*4])*p[0]+double(transform[k*4+1])*p[1]+
                             double(transform[k*4+2])*p[2]+transform[k*4+3];
                    if(normals) {
                        const float *n=a.root_normals.data()+size_t(id)*3u;
                        for(unsigned k=0;k<3;++k)
                            v[k+3]=double(normal_matrix[k*3])*n[0]+
                                   double(normal_matrix[k*3+1])*n[1]+double(normal_matrix[k*3+2])*n[2];
                    }
                    if(uvs) {
                        v[6]=a.root_uvs[size_t(id)*2u];v[7]=a.root_uvs[size_t(id)*2u+1u];
                    }
                }
            }
            if(!area(tri[0],tri[1],tri[2]))continue;
            Cell a{},b{};
            for(unsigned k=0;k<3;++k) {
                a[k]=coordinate(std::min({tri[0][k],tri[1][k],tri[2][k]}),size);
                b[k]=coordinate(std::max({tri[0][k],tri[1][k],tri[2][k]}),size);
            }
            if(wanted) {
                const Key single{a,material,flags};
                if(a==b) {
                    if(accepts(a))append(single,color,tri[0],tri[1],tri[2]);
                    continue;
                }
                // Visit only requested cells whose X coordinate overlaps.
                // Most terrain triangles take the single-cell path above.
                auto begin=wanted->lower_bound(Cell{a[0],std::numeric_limits<int64_t>::min(),
                    std::numeric_limits<int64_t>::min()});
                for(auto it=begin;it!=wanted->end()&&(*it)[0]<=b[0];++it) {
                    const auto &cell=*it;
                    bool hit=true;
                    for(unsigned k=0;k<3;++k)hit=hit&&cell[k]>=a[k]&&cell[k]<=b[k];
                    if(!hit)continue;
                    std::vector<Vertex> poly(tri.begin(),tri.end());
                    for(unsigned k=0;k<3&&poly.size()>=3u;++k) {
                        clip(poly,k,cell[k]*size,true);
                        clip(poly,k,(cell[k]+1)*size,false);
                    }
                    const Key key{cell,material,flags};
                    for(size_t i=1;i+1<poly.size();++i)
                        append(key,color,poly[0],poly[i],poly[i+1]);
                }
                continue;
            }
            // Clip one axis at a time; large diagonal triangles do not
            // allocate empty cells and planar faces have one owning layer.
            for(int64_t x=a[0];x<=b[0];++x) {
                std::vector<Vertex> px(tri.begin(),tri.end());
                clip(px,0,x*size,true);clip(px,0,(x+1)*size,false);
                if(px.size()<3u)continue;
                for(int64_t y=a[1];y<=b[1];++y) {
                    auto py=px;
                    clip(py,1,y*size,true);clip(py,1,(y+1)*size,false);
                    if(py.size()<3u)continue;
                    for(int64_t z=a[2];z<=b[2];++z) {
                        auto pz=py;
                        clip(pz,2,z*size,true);clip(pz,2,(z+1)*size,false);
                        if(pz.size()<3u)continue;
                        const Key key{Cell{x,y,z},material,flags};
                        for(size_t i=1;i+1<pz.size();++i)
                            append(key,color,pz[0],pz[i],pz[i+1]);
                    }
                }
            }
        }
    }
};
}
