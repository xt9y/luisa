#include "nanite-basic-scratch-capacity.inl"
// Frame-only scratch resources. A candidate may acquire handles but must
// never initialize or dispatch these buffers on its private upload stream.
// Every consumer is ordered on the runtime stream after snapshot publication.
struct BasicScratch {
    struct Entry {
        const void *type;
        size_t count;
        std::shared_ptr<void> resource;
    };
    template<class T> static const void *tag() noexcept {
        static const char value=0;
        return &value;
    }
    std::map<std::string,Entry> entries;
    size_t retained_bytes{},allocated_bytes{},retained_resources{},allocated_resources{},spare_bytes{};
    template<class Resource,class Create> Resource get(const char *name,size_t count,
        size_t stride,const BasicScratch *previous,Create create,bool grow=false) {
        require(entries.find(name)==entries.end(),"Duplicate runtime scratch name");
        const Entry *old=nullptr;
        if(previous) {
            auto it=previous->entries.find(name);
            if(it!=previous->entries.end()&&it->second.type==tag<Resource>())old=&it->second;
        }
        const size_t capacity=BasicScratchCapacity::choose(count,old?old->count:0u,stride,
            BasicScratchCapacity::budget-spare_bytes,grow);
        std::shared_ptr<Resource> resource;
        if(old&&old->count==capacity)
            resource=std::static_pointer_cast<Resource>(old->resource);
        if(resource) {
            retained_bytes+=capacity*stride;
            ++retained_resources;
        } else {
            resource=std::make_shared<Resource>(create(capacity));
            allocated_bytes+=capacity*stride;
            ++allocated_resources;
        }
        spare_bytes+=(capacity-count)*stride;
        entries.emplace(name,Entry{tag<Resource>(),capacity,resource});
        return *resource;
    }
};
