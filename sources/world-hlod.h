#pragma once
// Offline aggregate hierarchy sidecar for the basic world archive. The
// source archive stays unchanged. Exact coverage membership, not bounds
// heuristics at runtime, decides which placements may be suppressed.
namespace world_hlod {
using namespace nanite_detail;
using namespace world_archive;
namespace fs=std::filesystem;
constexpr uint64_t magic=0x31444f4c48414eull;
constexpr size_t member_limit=262144u,tile_limit=4096u,triangle_limit=65536u;
struct Tile {BasicCell cell;uint64_t first,count;};
struct Header {
    uint64_t tag=magic,base_size{},base_stamp{},proxy_size{},proxy_stamp{};
    uint32_t version=2u,factor{};
    uint64_t tiles{},members{};
};
inline uint64_t stamp(const std::string &path) {
    return uint64_t(fs::last_write_time(path).time_since_epoch().count());
}
inline int64_t divide(int64_t value,int64_t factor) noexcept {
    return value/factor-int64_t(value%factor<0);
}
inline BasicCell parent(BasicCell cell,uint32_t factor) noexcept {
    for(auto &v:cell)v=divide(v,factor);
    return cell;
}
inline std::string proxy_path(const std::string &base,uint32_t factor=0u) {
    return base+".hlod"+(factor?"."+std::to_string(factor):std::string{})+".nanite";
}
inline std::string manifest_path(const std::string &base,uint32_t factor=0u) {
    return base+".hlod"+(factor?"."+std::to_string(factor):std::string{})+".coverage";
}
inline bool contained(const BasicArchive::Prototype &p,const ChunkInstance &instance,
    BasicCell cell,double size) {
    for(unsigned row=0;row<3u;++row) {
        double lo=instance.transform[row*4u+3u],hi=lo;
        for(unsigned k=0;k<3u;++k) {
            const double a=double(instance.transform[row*4u+k])*p.lo[k];
            const double b=double(instance.transform[row*4u+k])*p.hi[k];
            lo+=std::min(a,b);hi+=std::max(a,b);
        }
        if(!std::isfinite(lo)||!std::isfinite(hi)||lo<double(cell[row])*size||
            hi>double(cell[row]+1)*size)return false;
    }
    return true;
}
inline std::array<float,3> decode_normal(uint bits) {
    float x=float(bits&65535u)*(2.f/65535.f)-1.f,y=float(bits>>16u)*(2.f/65535.f)-1.f;
    float z=1.f-std::abs(x)-std::abs(y);
    if(z<0.f) {
        const float old=x;
        x=(1.f-std::abs(y))*std::copysign(1.f,old);
        y=(1.f-std::abs(old))*std::copysign(1.f,y);
    }
    const float l=std::sqrt(x*x+y*y+z*z);
    return {x/l,y/l,z/l};
}
struct Batch {
    std::vector<float> positions,normals,uvs;
    std::array<float,4> color{};
};
using BatchKey=std::tuple<uint,std::array<float,4>,uint>;
inline void append_mesh(std::map<BatchKey,Batch> &batches,const BasicArchive &base,
    const ChunkInstance &instance,const BasicArchive::Prototype &p,BasicCell cell,double size,
    const std::function<void()> &checkpoint) {
    const auto &asset=base.assets[instance.mesh];
    const auto source=base.span<uint>(p.cuts.front().offset,p.cuts.front().count);
    float normal_matrix[9]{};
    const bool normal_valid=inverse_transpose_normal_matrix(instance.transform,normal_matrix);
    uint cached=INVALID;
    std::vector<uint4> words;
    for(uint id:source) {
        if(checkpoint)checkpoint();
        check(id<p.clusters.size(),"Invalid HLOD source cluster");
        const auto &c=p.clusters[id];
        check(c.refined==INVALID&&c.page<p.pages.size()&&c.triangles<=LANES,"Invalid HLOD exact cut");
        if(c.page!=cached) {
            const auto &page=p.pages[c.page];
            check(page.count<=4096u,"HLOD decode page exceeds bounded cook capacity");
            Page input;
            input.count=page.count;input.mapped_size=size_t(page.size);
            input.mapped_bytes=base.bytes(page.offset,page.size);
            words=decode_geometry_page(input,false);cached=c.page;
        }
        check(c.local<words.size()/WORDS_PER_CLUSTER,"Invalid HLOD source page offset");
        const auto *raw=words.data()+size_t(c.local)*WORDS_PER_CLUSTER;
        for(uint tri=0;tri<c.triangles;++tri) {
            const uint packed=raw[tri].w;
            std::array<uint,3> ids{packed&255u,(packed>>8u)&255u,(packed>>16u)&255u};
            check(ids[0]<LANES&&ids[1]<LANES&&ids[2]<LANES,"Invalid HLOD source triangle");
            uint flags=raw[LANES+ids[0]].w&raw[LANES+ids[1]].w&raw[LANES+ids[2]].w&3u;
            if(!normal_valid)flags&=~1u;
            auto &batch=batches[{asset.material,asset.color,flags}];batch.color=asset.color;
            for(uint index:ids) {
                const auto v=raw[index],attribute=raw[LANES+index];
                const float p[3]={std::bit_cast<float>(v.x),std::bit_cast<float>(v.y),std::bit_cast<float>(v.z)};
                for(unsigned row=0;row<3u;++row) {
                    double value=double(instance.transform[row*4u+3u])-double(cell[row])*size;
                    for(unsigned k=0;k<3u;++k)value+=double(instance.transform[row*4u+k])*p[k];
                    check(std::isfinite(value)&&std::abs(value)<FLT_MAX,"Invalid HLOD vertex");
                    batch.positions.push_back(float(value));
                }
                if(flags&1u) {
                    const auto normal=decode_normal(attribute.x);
                    std::array<float,3> transformed{};
                    for(unsigned row=0;row<3u;++row)
                        for(unsigned k=0;k<3u;++k)transformed[row]+=normal_matrix[row*3u+k]*normal[k];
                    const float length=std::sqrt(transformed[0]*transformed[0]+transformed[1]*transformed[1]+transformed[2]*transformed[2]);
                    for(float value:transformed)batch.normals.push_back(length>1.e-20f&&std::isfinite(length)?value/length:0.f);
                }
                if(flags&2u) {
                    batch.uvs.push_back(std::bit_cast<float>(attribute.y));
                    batch.uvs.push_back(std::bit_cast<float>(attribute.z));
                }
            }
        }
    }
}
inline void emit(nanite_scene *target,uint chunk,BasicCell cell,double size,
    const BatchKey &key,Batch &batch,world_spool::Cook &spool) {
    auto &s=*target->data;
    const auto [material,color,flags]=key;
    const size_t vertices=batch.positions.size()/3u;
    std::vector<uint> remap(vertices),indices(vertices);
    std::array<nanite_meshopt_Stream,3> streams{};
    size_t count=0u;
    streams[count++]={batch.positions.data(),3u*sizeof(float),3u*sizeof(float)};
    if(flags&1u)streams[count++]={batch.normals.data(),3u*sizeof(float),3u*sizeof(float)};
    if(flags&2u)streams[count++]={batch.uvs.data(),2u*sizeof(float),2u*sizeof(float)};
    const size_t unique=nanite_meshopt_generateVertexRemapMulti(remap.data(),
        static_cast<const uint *>(nullptr),vertices,vertices,streams.data(),count);
    nanite_meshopt_remapIndexBuffer(indices.data(),static_cast<const uint *>(nullptr),vertices,remap.data());
    auto weld=[&](std::vector<float> &v,size_t stride) {
        if(v.empty())return;
        std::vector<float> result(unique*stride);
        nanite_meshopt_remapVertexBuffer(result.data(),v.data(),vertices,stride*sizeof(float),remap.data());
        v.swap(result);
    };
    weld(batch.positions,3u);weld(batch.normals,3u);weld(batch.uvs,2u);
    nanite_mesh mesh{};
    mesh.positions=batch.positions.data();mesh.vertex_count=unique;
    mesh.indices=indices.data();mesh.index_count=indices.size();
    mesh.normals=batch.normals.empty()?nullptr:batch.normals.data();
    mesh.uvs=batch.uvs.empty()?nullptr:batch.uvs.data();
    mesh.material_id=material;mesh.double_sided=true;
    std::copy(color.begin(),color.end(),mesh.base_color);
    const uint id=nanite_add_mesh(target,&mesh);
    check(id!=INVALID,nanite_error());
    auto &a=s.assets[id];
    std::vector<float>().swap(a.root_positions);std::vector<float>().swap(a.root_normals);
    std::vector<float>().swap(a.root_uvs);std::vector<uint>().swap(a.root_indices);
    spool.drain_pages(s);
    const float matrix[16]={1,0,0,0,0,1,0,0,0,0,1,0,
        float(cell[0]*size),float(cell[1]*size),float(cell[2]*size),1};
    insert_chunk_instance(s,chunk,id,matrix);
}
inline bool cook(const std::string &path,uint32_t factor,const std::function<void()> &checkpoint={}) {
    check(factor==2u||factor==4u||factor==8u,"HLOD factor must be 2, 4 or 8");
    auto base=open_basic(path);
    check(base->cells.size()<=1048576u,"HLOD prototype cooker cell directory exceeds bounded capacity");
    const auto output=proxy_path(path,factor);
    const double size=double(base->chunk_size)*factor;
    check(size<=8192.,"HLOD cell extent exceeds cooker range");
    std::map<BasicCell,std::vector<const BasicCellRecord *>> groups;
    for(const auto &cell:base->cells)groups[parent(cell.cell,factor)].push_back(&cell);
    auto target=std::shared_ptr<nanite_scene>(nanite_scene_create(),nanite_scene_destroy);
    check(bool(target),"Cannot create HLOD scene");
    auto &s=*target->data;
    s.basic_hierarchy_cook=true;s.spatial_chunk_size=float(size);
    world_spool::Cook spool(output);spool.bind(s);
    Header header;header.base_size=base->mapping.size;header.base_stamp=stamp(path);header.factor=factor;
    std::vector<Tile> tiles;
    std::vector<BasicHlodPlacementKey> members;
    for(const auto &[cell,records]:groups) {
        if(checkpoint)checkpoint();
        if(tiles.size()>=tile_limit||members.size()>=member_limit)break;
        std::map<BasicHlodPlacementKey,const ChunkInstance *> selected;
        size_t triangles=0u;
        bool exceeds=false;
        for(const auto *record:records) {
            for(const auto &instance:base->span<ChunkInstance>(record->offset,record->count)) {
                if(checkpoint)checkpoint();
                const auto key=basic_hlod_key(instance);
                if(selected.count(key))continue;
                const auto p=base->prototype(instance.mesh,checkpoint);
                if(!contained(p,instance,cell,size))continue;
                const auto ids=base->span<uint>(p.cuts.front().offset,p.cuts.front().count);
                size_t cost=0u;
                for(uint id:ids) {check(id<p.clusters.size(),"Invalid HLOD cluster ID");cost+=p.clusters[id].triangles;}
                if(cost>triangle_limit-triangles||selected.size()>=4096u) {exceeds=true;break;}
                triangles+=cost;selected.emplace(key,&instance);
            }
            if(exceeds)break;
        }
        if(exceeds||selected.size()<8u||selected.size()>member_limit-members.size())continue;
        std::map<BatchKey,Batch> batches;
        for(const auto &[key,instance]:selected) {
            (void)key;
            append_mesh(batches,*base,*instance,base->prototype(instance->mesh,checkpoint),cell,size,checkpoint);
        }
        if(batches.empty()||batches.size()>=selected.size())continue;
        const uint chunk=narrow(s.chunks.size());
        s.chunks.emplace_back();s.spatial_chunks.emplace(cell,chunk);
        for(auto &[key,batch]:batches)if(!batch.positions.empty())
            emit(target.get(),chunk,cell,size,key,batch,spool);
        tiles.push_back({cell,members.size(),selected.size()});
        for(const auto &[key,instance]:selected) {(void)instance;members.push_back(key);}
    }
    if(tiles.empty()) {
        std::fprintf(stderr,"[world-hlod] no eligible aggregate tiles at factor %u\n",factor);
        return false;
    }
    spool.finish(s,checkpoint);
    check(nanite_prepare_scene(target.get())!=0,nanite_error());
    write_basic(output,*target,checkpoint);
    check(fs::file_size(path)==header.base_size&&stamp(path)==header.base_stamp,"Base archive changed during HLOD cook");
    header.proxy_size=fs::file_size(output);header.proxy_stamp=stamp(output);
    header.tiles=tiles.size();header.members=members.size();
    const auto manifest=manifest_path(path,factor),temporary=manifest+".tmp";
    {
        std::ofstream out(temporary,std::ios::binary|std::ios::trunc);
        out.write(reinterpret_cast<const char *>(&header),sizeof(header));
        out.write(reinterpret_cast<const char *>(tiles.data()),std::streamsize(tiles.size()*sizeof(Tile)));
        out.write(reinterpret_cast<const char *>(members.data()),std::streamsize(members.size()*sizeof(BasicHlodPlacementKey)));
        out.flush();check(bool(out),"HLOD coverage write failed");
    }
#ifdef _WIN32
    check(MoveFileExW(fs::path(temporary).wstring().c_str(),fs::path(manifest).wstring().c_str(),
        MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0,"Cannot publish HLOD manifest");
#else
    fs::rename(temporary,manifest);
#endif
    std::fprintf(stderr,"[world-hlod] factor %u: cooked %zu aggregate tiles covering %zu exact placements\n",factor,tiles.size(),members.size());
    return true;
}
struct LevelPlan {
    uint32_t factor{};
    std::shared_ptr<const BasicArchive> proxy;
    std::vector<BasicCell> cells;
    std::shared_ptr<const std::set<BasicHlodPlacementKey>> suppressed;
};
inline LevelPlan select_level(const std::string &path,const BasicArchive &base,std::span<const BasicCell> active,
    BasicCell center,uint32_t radius,BasicAxes axes,uint32_t factor,
    const std::set<BasicHlodPlacementKey> &blocked,const std::function<void()> &checkpoint) {
    auto output=proxy_path(path,factor),manifest=manifest_path(path,factor);
    // Accept a legacy single-tier sidecar only for its recorded factor.
    if(!fs::exists(output)||!fs::exists(manifest)) {
        output=proxy_path(path);manifest=manifest_path(path);
    }
    if(!fs::exists(output)||!fs::exists(manifest))return {};
    Header header;
    std::ifstream in(manifest,std::ios::binary);
    in.read(reinterpret_cast<char *>(&header),sizeof(header));
    if(!in||header.tag!=magic||header.version!=2u||
        header.factor!=factor||
        header.tiles>tile_limit||header.members>member_limit||
        header.base_size!=base.mapping.size||header.base_stamp!=stamp(path)||
        header.proxy_size!=fs::file_size(output)||header.proxy_stamp!=stamp(output))return {};
    if(fs::file_size(manifest)!=sizeof(Header)+header.tiles*sizeof(Tile)+header.members*sizeof(BasicHlodPlacementKey))return {};
    std::vector<Tile> tiles(size_t(header.tiles));
    std::vector<BasicHlodPlacementKey> members(size_t(header.members));
    in.read(reinterpret_cast<char *>(tiles.data()),std::streamsize(tiles.size()*sizeof(Tile)));
    in.read(reinterpret_cast<char *>(members.data()),std::streamsize(members.size()*sizeof(BasicHlodPlacementKey)));
    if(!in)return {};
    if(!std::is_sorted(tiles.begin(),tiles.end(),[](const Tile &a,const Tile &b){return a.cell<b.cell;})||
        std::adjacent_find(tiles.begin(),tiles.end(),[](const Tile &a,const Tile &b){return a.cell==b.cell;})!=tiles.end())return {};
    std::set<BasicCell> wanted;
    for(auto cell:active)wanted.insert(parent(cell,header.factor));
    auto suppressed=std::make_shared<std::set<BasicHlodPlacementKey>>();
    LevelPlan result;
    result.factor=factor;
    for(const auto &tile:tiles) {
        if(checkpoint)checkpoint();
        if(!wanted.count(tile.cell)||tile.first>members.size()||tile.count>members.size()-tile.first)continue;
        BasicCell lo{};
        double distance2=0.;
        bool valid=true;
        for(unsigned k=0;k<3u;++k) {
            if(std::abs(double(tile.cell[k]))>1073741824.){valid=false;break;}
            lo[k]=tile.cell[k]*int64_t(header.factor);
            const double d=std::max({0.,double(lo[k])-center[k],double(center[k])-lo[k]-header.factor});
            distance2+=d*d;
        }
        if(!valid||distance2<double(header.factor)*header.factor*4.)continue;
        // Never replace a partial parent at a streaming boundary.
        for(uint x=0u;x<header.factor&&valid;++x)
            for(uint y=0u;y<header.factor&&valid;++y)
                for(uint z=0u;z<header.factor;++z)
                    if(!stream_cell_intersects({lo[0]+x,lo[1]+y,lo[2]+z},center,radius,axes)){valid=false;break;}
        if(!valid||blocked.size()+suppressed->size()>131072u||
            tile.count>131072u-blocked.size()-suppressed->size())continue;
        // Admission is atomic at tile granularity. A partially overlapping
        // finer aggregate cannot be drawn without duplicating coarse geometry.
        std::set<BasicHlodPlacementKey> candidate;
        for(size_t i=0u;i<tile.count;++i) {
            const auto &key=members[tile.first+i];
            if(key.mesh>=base.assets.size()||!candidate.insert(key).second)return {};
            if(blocked.count(key)||suppressed->count(key)) {valid=false;break;}
        }
        if(!valid||candidate.empty())continue;
        suppressed->insert(candidate.begin(),candidate.end());
        result.cells.push_back(tile.cell);
    }
    if(result.cells.empty())return {};
    // Reuse a live sidecar mapping across adjacent region generations.
    static std::mutex mutex;
    static std::map<std::pair<std::string,uint64_t>,std::weak_ptr<const BasicArchive>> cache;
    {
        std::lock_guard lock(mutex);
        for(auto it=cache.begin();it!=cache.end();) {
            if(it->second.expired())it=cache.erase(it);else ++it;
        }
        const auto key=std::pair{output,header.proxy_stamp};
        result.proxy=cache[key].lock();
        if(!result.proxy) {result.proxy=open_basic(output);cache[key]=result.proxy;}
    }
    if(result.proxy->chunk_size!=base.chunk_size*header.factor)return {};
    // All selected tiles must actually be present in the proxy archive.
    for(const auto &cell:result.cells) {
        const auto it=std::lower_bound(result.proxy->cells.begin(),result.proxy->cells.end(),cell,
            [](const BasicCellRecord &a,const BasicCell &b){return a.cell<b;});
        if(it==result.proxy->cells.end()||it->cell!=cell||!it->count)return {};
    }
    result.suppressed=std::move(suppressed);
    std::fprintf(stderr,"[world-hlod] factor %u: %zu parent tiles, %zu covered placements\n",factor,result.cells.size(),result.suppressed->size());
    return result;
}
struct Plan {
    std::vector<LevelPlan> levels;
    std::vector<std::array<int64_t,4>> cells;
    std::vector<uint64_t> archives;
    std::shared_ptr<const std::set<BasicHlodPlacementKey>> suppressed;
};
inline Plan select(const std::string &path,const BasicArchive &base,std::span<const BasicCell> active,
    BasicCell center,uint32_t radius,BasicAxes axes,const std::function<void()> &checkpoint={}) {
    Plan result;
    if(!env_enabled("NANITE_BASIC_WORLD_HLOD")||env_enabled("NANITE_BASIC_REFERENCE")||
        env_enabled("NANITE_BASIC_NO_LOD")||active.empty())return result;
    auto covered=std::make_shared<std::set<BasicHlodPlacementKey>>();
    for(uint32_t factor:{8u,4u,2u}) {
        auto level=select_level(path,base,active,center,radius,axes,factor,*covered,checkpoint);
        if(!level.proxy)continue;
        covered->insert(level.suppressed->begin(),level.suppressed->end());
        for(const auto &cell:level.cells)result.cells.push_back({factor,cell[0],cell[1],cell[2]});
        result.archives.push_back(level.proxy->identity);
        level.suppressed.reset();
        result.levels.push_back(std::move(level));
    }
    if(!result.levels.empty())result.suppressed=std::move(covered);
    return result;
}
}
