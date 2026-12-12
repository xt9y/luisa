// No region-local resource is captured by these kernels. Bind current
// buffers and counts at dispatch; the executable outlives scene snapshots.
static lcompute::Bool basic_in_render_volume(lcompute::Float4 b,
    lcompute::Float4 center,lcompute::Float4 inv) {
    using namespace lcompute;
    Float3 delta=abs(b.xyz()-center.xyz());
    Float r=max(b.w,0.f);
    Float3 nearest=max(delta-r,make_float3(0.f))*inv.xyz();
    Float normalized=length(delta*inv.xyz());
    Float reach=r*max(inv.x,max(inv.y,inv.z));
    return !((dot(nearest,nearest)>1.00001f)|(normalized>1.00001f+reach));
}

static auto acquire_basic_hierarchy_programs(lcompute::Device &gpu) {
    using namespace lcompute;
    auto build=[&] {
        auto reset_draws=gpu.compile<1>([](BufferVar<uint> draws,UInt count) {
            UInt i=dispatch_id().x;
            if_(i>=count,[&]{return_();});
            draws->write(i*4u+1u,0u);
        });
        auto reset_blocks=gpu.compile<1>([](BufferVar<uint> active_count,
            BufferVar<uint> counts,BufferVar<uint> queue,UInt levels,UInt root_index) {
            UInt i=dispatch_id().x;
            if_(i>=levels,[&]{return_();});
            if_(i==0u,[&]{active_count->write(0u,0u);});
            Bool root=i==levels-1u;
            counts->write(i,cast<uint>(root));
            if_(root,[&]{queue->write(root_index,root_index);});
        });
        auto prepare_hierarchy=gpu.compile<1>([](IndirectDispatchBufferVar args,
            BufferVar<uint> counts,UInt level) {
            UInt n=counts->read(level);
            set_indirect_candidate_blocks64(args,n/64u+cast<uint>((n%64u)!=0u));
        });
        auto prepare_visible=gpu.compile<1>([](IndirectDispatchBufferVar args,BufferVar<uint> count) {
            set_indirect_candidate_blocks64(args,count->read(0u));
        });
        auto cull=gpu.compile<2>([](BufferVar<uint> counts,BufferVar<uint> queue,
            BufferVar<float4> bounds,BufferVar<uint2> metadata,
            BufferVar<uint> active_count,BufferVar<uint> active,
            UInt level,UInt first,UInt next_first,
            Float4 eye,Float4 fwd,Float4 right,Float4 up,Float4 volume_center,Float4 volume_inv) {
            set_block_size(64u,1u,1u);
            UInt i=dispatch_id().x+dispatch_id().y*(65535u*64u);
            if_(i>=counts->read(level),[&]{return_();});
            UInt node=queue->read(first+i);
            Float4 bound=bounds->read(node);
            if_(!basic_in_render_volume(bound,volume_center,volume_inv)|
                !in_frustum(bound,eye,fwd,right,up),[&]{return_();});
            UInt2 meta=metadata->read(node);
            if_(meta.x==INVALID,[&]{
                UInt slot=active_count->atomic(0u).fetch_add(1u);
                active->write(slot,meta.y);
            }).else_([&]{
                UInt slot=counts->atomic(level-1u).fetch_add(meta.y);
                for(auto j:dynamic_range(meta.y))queue->write(next_first+slot+j,meta.x+j);
            });
        });
        return std::tuple{reset_draws,reset_blocks,prepare_hierarchy,prepare_visible,cull};
    };
    using Programs=decltype(build());
    static std::mutex mutex;
    static std::map<lcompute::Device *,std::weak_ptr<Programs>> cache;
    if(!env_enabled("NANITE_BASIC_RETAIN_METADATA")&&!env_enabled("NANITE_BASIC_RETAIN_HIERARCHY_PROGRAMS"))
        return std::make_shared<Programs>(build());
    std::lock_guard lock(mutex);
    for(auto it=cache.begin();it!=cache.end();) {
        if(it->second.expired())it=cache.erase(it);else ++it;
    }
    if(auto it=cache.find(&gpu);it!=cache.end())
        if(auto programs=it->second.lock())return programs;
    auto programs=std::make_shared<Programs>(build());
    cache[&gpu]=programs;
    return programs;
}
