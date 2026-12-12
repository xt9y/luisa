#pragma once
// Each XYZ cell has a cache entry referencing an immutable regional pack.
// Empty cells are cached too. Prototypes are shared within each pack.
namespace regional_chunks {
namespace fs=std::filesystem;
using basic_chunks::Cell;
using Cells=std::set<Cell>;
inline Cells sphere(Cell center,uint32_t radius,world_archive::BasicAxes axes={}) {
    Cells result;
    const int64_t rx=axes[0]?int64_t(axes[0])+1:radius;
    const int64_t ry=axes[1]?int64_t(axes[1])+1:radius;
    const int64_t rz=axes[2]?int64_t(axes[2])+1:radius;
    for(int64_t x=-rx;x<=rx;++x)
        for(int64_t y=-ry;y<=ry;++y)
            for(int64_t z=-rz;z<=rz;++z) {
                Cell cell{center[0]+x,center[1]+y,center[2]+z};
                if(world_archive::stream_cell_intersects(cell,center,radius,axes))result.insert(cell);
            }
    return result;
}
inline fs::path directory(const std::string &archive,float size) {
    return fs::path(archive+".chunks-v4") / std::to_string(std::bit_cast<uint32_t>(size));
}
inline fs::path entry(const fs::path &dir,const Cell &cell) {
    return dir/(std::to_string(cell[0])+"_"+std::to_string(cell[1])+"_"+std::to_string(cell[2])+".cell");
}
using PackValidation=std::map<fs::path,bool>;
inline fs::path cached_pack(const fs::path &dir,const Cell &cell,const std::string &source,float size,
                            PackValidation &validated) {
    std::ifstream in(entry(dir,cell));
    std::string name;
    if(!(in>>name)||name.empty()||fs::path(name).filename().string()!=name||
        name.rfind("pack-",0)!=0||fs::path(name).extension()!=".nanite")return {};
    const auto path=dir/name;
    auto [it,inserted]=validated.try_emplace(path,false);
    if(inserted)it->second=world_archive::current(path.string(),source,size);
    if(!it->second)return {};
    return path;
}
inline Cells missing(const fs::path &dir,const Cells &cells,const std::string &source,float size) {
    Cells result;
    PackValidation validated;
    for(const auto &c:cells)if(cached_pack(dir,c,source,size,validated).empty())result.insert(c);
    return result;
}
inline void publish(const fs::path &dir,const Cell &cell,const std::string &name) {
    const auto path=entry(dir,cell);
    auto temp=path;temp+="."+name+".tmp";
    {
        std::ofstream out(temp,std::ios::trunc);
        out<<name<<'\n';
        out.flush();
        world_archive::check(bool(out),"Cannot write chunk cache entry");
    }
#ifdef _WIN32
    world_archive::check(MoveFileExW(temp.wstring().c_str(),path.wstring().c_str(),
        MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0,"Cannot publish chunk entry");
#else
    fs::rename(temp,path);
#endif
}
inline openusd::Region query(const Cells &cells,float size) {
    nanite_detail::require(!cells.empty(),"Empty regional cook request");
    Cell lo=*cells.begin(),hi=lo;
    for(const auto &c:cells)for(unsigned k=0;k<3;++k) {
        lo[k]=std::min(lo[k],c[k]);hi[k]=std::max(hi[k],c[k]);
    }
    openusd::Region result;
    result.square=true;result.vertical=true;
    for(unsigned k=0;k<3;++k) {
        result.center[k]=(double(lo[k])+double(hi[k])+1.)*size*.5;
        result.radius=std::max(result.radius,(double(hi[k]-lo[k])+1.)*size*.5);
    }
    result.cell_filter=[&cells,size](const openusd::PlacementBounds &b) {
        // Restrict the search to the overlapping X slab instead of
        // scanning every cell in a large sphere for each USD placement.
        const int64_t first=basic_chunks::coordinate(b.min_x,size)-1;
        const int64_t last=basic_chunks::coordinate(b.max_x,size);
        auto it=cells.lower_bound(Cell{first,std::numeric_limits<int64_t>::min(),
            std::numeric_limits<int64_t>::min()});
        for(;it!=cells.end()&&(*it)[0]<=last;++it) {
            const auto &c=*it;
            if(b.max_x<double(c[0])*size || b.min_x>double(c[0]+1)*size ||
               b.max_z<double(c[2])*size || b.min_z>double(c[2]+1)*size)continue;
            if(b.vertical && (b.max_y<double(c[1])*size ||
                              b.min_y>double(c[1]+1)*size))continue;
            return true;
        }
        return false;
    };
    return result;
}
inline void cook(const std::string &source,const std::string &archive,float size,
                 Cell center,uint32_t radius,const std::function<void()> &checkpoint,
                 const openusd::ImportObserver &observer,
                 openusd::RegionalReader *persistent_reader=nullptr,world_archive::BasicAxes axes={}) {
    using namespace nanite_detail;
    const auto dir=directory(archive,size);
    fs::create_directories(dir);
    const auto requested=missing(dir,sphere(center,radius,axes),source,size);
    if(requested.empty())return;
    std::fprintf(stderr,"[chunks] regional import: %zu missing cells, no world cook\n",requested.size());
    const auto nonce=std::chrono::steady_clock::now().time_since_epoch().count();
    world_spool::Scratch reservation(dir/"reservation");
    const auto name="pack-"+std::to_string(nonce)+"-"+reservation.directory.filename().string()+".nanite";
    const auto path=dir/name;
    auto target=std::shared_ptr<nanite_scene>(nanite_scene_create(),nanite_scene_destroy);
    require(bool(target),"Cannot create regional scene");
    auto &s=*target->data;
    world_spool::Cook spool(path);
    spool.bind(s);
    {
        basic_chunks::Cooker cooker(target.get(),size,[&]{spool.drain_pages(s);},checkpoint,&requested);
        std::vector<uint> mesh_ids;
        std::vector<std::vector<openusd::AssemblyPart>> assemblies;
        std::map<std::string,uint> materials;
        std::unique_ptr<openusd::RegionalReader> local;
        if(!persistent_reader)local=std::make_unique<openusd::RegionalReader>(source.c_str());
        auto &reader=persistent_reader?*persistent_reader:*local;
        const auto region=query(requested,size);
        reader.prepare_region(region,checkpoint);
        reader.stream(region,
            [&](uint id,scene::Mesh &&mesh,const scene::Material &material) {
                if(checkpoint)checkpoint();
                require(id==mesh_ids.size(),"Nonsequential regional mesh ID");
                auto [it,inserted]=materials.try_emplace(material.source_path,narrow(materials.size()));
                (void)inserted;
                mesh_ids.push_back(cooker.receive(std::move(mesh),material,it->second));
            },
            [&](uint id,const std::array<float,12> &transform) {
                cooker.add(mesh_ids.at(id),transform);
            },
            [&](uint id,std::vector<openusd::AssemblyPart> &&parts) {
                require(id==assemblies.size(),"Nonsequential regional assembly ID");
                for(auto &part:parts)part.mesh_id=mesh_ids.at(part.mesh_id);
                assemblies.push_back(std::move(parts));
            },
            [&](uint id,const std::array<float,12> &transform) {
                for(const auto &part:assemblies.at(id)) {
                    std::array<float,12> combined;
                    compose_transform(transform,part.transform,combined);
                    cooker.add(part.mesh_id,combined);
                }
            },{},nullptr,checkpoint,&observer);
        if(!persistent_reader)reader.release_stage();
        cooker.flush();
    }
    spool.finish(s,checkpoint);
    require(nanite_prepare_scene(target.get())!=0,nanite_error());
    world_archive::write_basic(path.string(),*target,checkpoint);
    for(const auto &c:requested) {
        if(checkpoint)checkpoint();
        publish(dir,c,name);
    }
    std::fprintf(stderr,"[chunks] cached %zu cells in regional pack\n",requested.size());
}
inline std::shared_ptr<const world_archive::BasicArchive> open_cached_pack(const fs::path &path) {
    // Pack names are immutable. Reuse a live mapping while either region
    // references it, preserving page identities without retaining dead packs.
    static std::mutex mutex;
    static std::map<fs::path,std::weak_ptr<const world_archive::BasicArchive>> mappings;
    std::lock_guard lock(mutex);
    if(auto existing=mappings[path].lock())return existing;
    for(auto it=mappings.begin();it!=mappings.end();) {
        if(it->second.expired())it=mappings.erase(it);
        else ++it;
    }
    auto archive=world_archive::open_basic(path.string());
    mappings[path]=archive;
    return archive;
}
inline world_archive::BasicSnapshot load(const std::string &source,const std::string &archive,
        float size,Cell center,uint32_t radius,const nanite_config &config,
        const std::function<void()> &checkpoint,world_archive::BasicAxes axes={}) {
    const auto dir=directory(archive,size);
    std::map<fs::path,Cells> packs;
    PackValidation validated;
    for(const auto &c:sphere(center,radius,axes)) {
        if(checkpoint)checkpoint();
        auto path=cached_pack(dir,c,source,size,validated);
        world_archive::check(!path.empty(),"Requested cell has no completed cache entry");
        packs[path].insert(c);
    }
    std::vector<world_archive::BasicSelection> selections;
    for(auto &[path,cells]:packs) {
        if(checkpoint)checkpoint();
        selections.push_back({open_cached_pack(path),std::move(cells)});
    }
    return world_archive::extract_basic(selections,center,radius,size,config,checkpoint,axes);
}
}
