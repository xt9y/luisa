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
    size_t retained_bytes{},allocated_bytes{},retained_resources{},allocated_resources{};
    template<class Resource,class Create> Resource get(const char *name,size_t count,
        size_t bytes,const BasicScratch *previous,Create create) {
        require(entries.find(name)==entries.end(),"Duplicate runtime scratch name");
        std::shared_ptr<Resource> resource;
        if(previous) {
            auto it=previous->entries.find(name);
            if(it!=previous->entries.end()&&it->second.type==tag<Resource>()&&it->second.count==count)
                resource=std::static_pointer_cast<Resource>(it->second.resource);
        }
        if(resource) {
            retained_bytes+=bytes;
            ++retained_resources;
        } else {
            resource=std::make_shared<Resource>(create());
            allocated_bytes+=bytes;
            ++allocated_resources;
        }
        entries.emplace(name,Entry{tag<Resource>(),count,resource});
        return *resource;
    }
};
