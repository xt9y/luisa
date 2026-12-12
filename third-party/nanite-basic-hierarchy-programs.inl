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
            BufferVar<uint> counts,BufferVar<uint> queue,UInt levels,UInt root_index,UInt root_node) {
            UInt i=dispatch_id().x;
            if_(i>=levels,[&]{return_();});
            if_(i==0u,[&]{active_count->write(0u,0u);});
            Bool root=i==levels-1u;
            counts->write(i,cast<uint>(root));
            if_(root,[&]{queue->write(root_index,root_node);});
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
            BufferVar<float4> bounds,BufferVar<uint2> metadata,BufferVar<uint> children,
            BufferVar<uint> active_count,BufferVar<uint> active,
            Bool indexed,UInt level,UInt first,UInt next_first,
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
                for(auto j:dynamic_range(meta.y)) {
                    UInt child=meta.x+j;
                    if_(indexed,[&]{child=children->read(child);});
                    queue->write(next_first+slot+j,child);
                }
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

// Streaming shaders bind the published generation at dispatch time.
static auto acquire_basic_streaming_programs(lcompute::Device &gpu) {
    using namespace lcompute;
    auto build=[&] {
        auto prepare_cuts=gpu.compile<1>([](BufferVar<uint> dag_kind,BufferVar<uint> cut_ready,BufferVar<uint> cut_priority,
            BufferVar<uint2> cut_ranges,BufferVar<uint> cut_pages,BufferVar<uint> page_table,UInt draw_count) {
            UInt i=dispatch_id().x;
            if_(i>=draw_count,[&]{return_();});
            if_(dag_kind->read(i)!=0u,[&]{
                cut_ready->write(i,0u);cut_priority->write(i,0u);return_();
            });
            UInt2 range=cut_ranges->read(i);
            Bool ready=true;
            for(auto j:dynamic_range(range.y))
                if_(page_table->read(cut_pages->read(range.x+j))==INVALID,[&]{ready=false;});
            cut_ready->write(i,cast<uint>(ready));cut_priority->write(i,0u);
        });
        auto clear_epochs=gpu.compile<1>([](BufferVar<uint> request_epochs,UInt page_count) {
            UInt i=dispatch_id().x;
            if_(i<page_count,[&]{request_epochs->write(i,0u);});
        });
        auto clear_page_queue=gpu.compile<1>([](BufferVar<uint> request_queue_count,BufferVar<uint> request_queue_overflow) {
            request_queue_count->write(0u,0u);
            request_queue_overflow->write(0u,0u);
        });
        auto request_cut_pages=gpu.compile<1>([](BufferVar<uint> cut_priority,BufferVar<uint2> cut_ranges,BufferVar<uint> cut_pages,
            BufferVar<uint> request_epochs,BufferVar<uint> requests,BufferVar<uint> request_queue_count,
            BufferVar<uint> request_queue,BufferVar<uint> request_queue_overflow,UInt request_queue_capacity,UInt draw_count,UInt epoch) {
            UInt i=dispatch_id().x;
            if_(i>=draw_count,[&]{return_();});
            UInt rank=cut_priority->read(i);
            if_(rank==0u,[&]{return_();});
            UInt2 range=cut_ranges->read(i);
            for(auto j:dynamic_range(range.y)) {
                UInt page=cut_pages->read(range.x+j);
                UInt prior=request_epochs->atomic(page).exchange(epoch);
                requests->atomic(page).fetch_max(rank);
                if_(prior!=epoch,[&]{
                    UInt slot=request_queue_count->atomic(0u).fetch_add(1u);
                    if_(slot<request_queue_capacity,[&]{request_queue->write(slot,page);})
                    .else_([&]{request_queue_overflow->atomic(0u).fetch_add(1u);});
                });
            }
        });
        auto compact_page_requests=gpu.compile<1>([](BufferVar<uint> request_queue_count,BufferVar<uint> request_queue,BufferVar<uint2> compact_requests,
            BufferVar<uint> requests,UInt request_queue_capacity) {
            UInt i=dispatch_id().x;
            if_(i>=min(request_queue_count->read(0u),request_queue_capacity),[&]{return_();});
            UInt page=request_queue->read(i);
            compact_requests->write(i,make_uint2(page,requests->read(page)));
            requests->write(page,0u);
        });
        auto prepare_overflow_rank_clear=gpu.compile<1>([](IndirectDispatchBufferVar args,BufferVar<uint> request_queue_overflow,UInt page_count) {
            UInt count=ite(request_queue_overflow->read(0u)!=0u,page_count,0u);
            set_indirect_candidate_blocks64(args,count/64u+cast<uint>((count%64u)!=0u));
        });
        auto clear_overflow_ranks=gpu.compile<2>([](BufferVar<uint> request_queue_overflow,BufferVar<uint> requests,UInt page_count) {
            set_block_size(64u,1u,1u);
            if_(request_queue_overflow->read(0u)==0u,[&]{return_();});
            UInt i=dispatch_id().x+dispatch_id().y*(65535u*64u);
            if_(i<page_count,[&]{requests->write(i,0u);});
        });
        return std::tuple{prepare_cuts,clear_epochs,clear_page_queue,request_cut_pages,
            compact_page_requests,prepare_overflow_rank_clear,clear_overflow_ranks};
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

// Count/reset maintenance has no immutable region-specific specialization.
static auto acquire_basic_raster_maintenance_programs(lcompute::Device &gpu) {
    using namespace lcompute;
    auto build=[&] {
        auto prepare_raster_batches=gpu.compile<1>([](BufferVar<uint4> raster_batch_meta,BufferVar<uint> draw_args,
                BufferVar<uint> raster_args,BufferVar<uint> dag_kind,UInt raster_batch_count) {
            UInt batch=dispatch_id().x;
            if_(batch>=raster_batch_count,[&]{return_();});
            UInt4 meta=raster_batch_meta->read(batch);
            UInt count=draw_args->read(meta.x*4u+1u);
            raster_args->write(batch*4u+1u,ite((meta.w==0u)&(dag_kind->read(meta.x)!=1u),count,0u));
        });
        auto snapshot_counts=gpu.compile<1>([](BufferVar<uint> dag_kind,BufferVar<uint> draw_args,
                BufferVar<uint> raster_args,BufferVar<uint> profile_counts,BufferVar<uint> raster_profile_counts,
                UInt draw_count,UInt raster_batch_count,Bool add) {
            UInt i=dispatch_id().x;
            if_(i<draw_count,[&]{
                UInt n=ite(dag_kind->read(i)==2u,0u,draw_args->read(i*4u+1u));
                if_(add,[&]{n+=profile_counts->read(i);});
                profile_counts->write(i,n);
            });
            if_(i<raster_batch_count,[&]{
                UInt n=raster_args->read(i*4u+1u);
                if_(add,[&]{n+=raster_profile_counts->read(i);});
                raster_profile_counts->write(i,n);
            });
        });
        return std::tuple{prepare_raster_batches,snapshot_counts};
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
