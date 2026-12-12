// Experimental GPU-generated cluster submission. Keep exact draw fallback
// until measured on both native Vulkan and MoltenVK.
    const bool compact_enabled=culling&&env_enabled("NANITE_BASIC_COMPACT_RASTER")&&
        scene.basic_local_cluster_bounds.size()==records.size()&&
        max_compact_candidates<=uint64_t(INVALID)&&raster_batch_count<=65535u;
    const uint compact_capacity=compact_enabled?
        std::max(1u,std::min(config.visible_cluster_capacity,262144u)):1u;
    auto compact_ranges=immutable_upload("compact_ranges",compact_enabled?raster_batch_ranges_cpu:std::vector<uint2>{});
    auto compact_bounds=immutable_upload("compact_bounds",compact_enabled?scene.basic_local_cluster_bounds:std::vector<float4>{});
    auto compact_count=scratch_buffer.operator()<uint>("compact_count",1u);
    auto compact_deferred_count=scratch_buffer.operator()<uint>("compact_deferred_count",1u);
    auto compact_recovery_count=scratch_buffer.operator()<uint>("compact_recovery_count",1u);
    auto compact_overflow=scratch_buffer.operator()<uint>("compact_overflow",1u);
    auto compact_deferred=scratch_buffer.operator()<uint2>("compact_deferred",compact_capacity);
    auto compact_histogram=scratch_buffer.operator()<uint>("compact_histogram",32u);
    auto compact_cursor=scratch_buffer.operator()<uint>("compact_cursor",32u);
    auto compact_queue=scratch_buffer.operator()<uint2>("compact_queue",compact_capacity);
    // Header stores 32 bucket offsets, then two words per visible cluster.
    auto compact_work=scratch_buffer.operator()<uint>("compact_work",32u+2u*compact_capacity);
    auto compact_args=scratch_buffer.operator()<uint>("compact_args",128u);
    auto compact_fallback=scratch_buffer.operator()<uint>("compact_fallback",compact_enabled?raster_batch_count*4u:1u);
    auto compact_dispatch=scratch_indirect("compact_dispatch");
    auto compact_recovery_dispatch=scratch_indirect("compact_recovery_dispatch");
    auto compact_shader=compact_enabled?
        create_hardware_raster_shader(gpu,false,true,voxel_selection,true,pages.packed_geometry,persistent_instances):
        std::shared_ptr<NativeRasterShader>{};

    auto compile_compact=[&](auto &&fn) {
        using Shader=decltype(gpu.compile<1>(fn));
        if(compact_enabled)return gpu.compile<1>(fn);
        return Shader{};
    };
    auto compact_reset=compile_compact([&](Bool initial) {
        UInt i=dispatch_id().x;
        if_(i==0u,[&]{
            compact_count->write(0u,0u);
            if_(initial,[&]{compact_deferred_count->write(0u,0u);compact_recovery_count->write(0u,0u);});
        });
        if_(i<32u,[&]{compact_histogram->write(i,0u);compact_cursor->write(i,0u);});
    });
    auto emit_compact_cluster=[&](UInt cluster,UInt id,UInt triangles) {
        UInt slot=compact_count->atomic(0u).fetch_add(1u);
        if_(slot<compact_capacity,[&]{
            compact_queue->write(slot,make_uint2(cluster,id));
            compact_histogram->atomic((triangles-1u)/4u).fetch_add(1u);
        });
    };
    auto compact_emit=compile_compact([&](Float4 eye,Float4 fwd,Float4 right,Float4 up,
        Float4 volume_center,Float4 volume_inv,Bool current_hzb,Bool historical,
        Float4 previous_eye,Float4 previous_fwd,Float4 previous_right,Float4 previous_up) {
        set_block_size(64u,1u,1u);
        UInt batch=dispatch_id().x/64u;
        if_(batch>=raster_batch_count,[&]{return_();});
        UInt n=raster_args->read(batch*4u+1u);
        if_(n==0u,[&]{return_();});
        UInt2 cr=compact_ranges->read(batch);
        UInt4 meta=raster_batch_meta->read(batch);
        UInt lane=dispatch_id().x%64u;
        for(auto j:dynamic_range(cr.y)) {
            UInt cluster=cr.x+j;
            UInt4 record=raster_list->read(cluster);
            Float4 local=compact_bounds->read(cluster);
            for(auto block:dynamic_range(n/64u+cast<uint>((n%64u)!=0u))) {
                UInt index=block*64u+lane;
                if_(index<n,[&]{
                    UInt id=instance_ids->read(meta.y+index);
                    Float4 bound=dag_world_bound(local,id);
                    Bool keep=true;
                    if_((bound.w>=0.f)&(bound.w<FLT_MAX),[&]{
                        keep=in_render_volume(bound,volume_center,volume_inv)&in_frustum(bound,eye,fwd,right,up);
                        if_(keep&current_hzb,[&]{
                            keep=!hidden_by_hzb(bound,eye,fwd,right,up);
                        });
                    });
                    if_(keep,[&]{
                        Bool defer=false;
                        if_(historical&(bound.w>=0.f)&(bound.w<FLT_MAX),[&]{
                            defer=hidden_by_hzb(bound,previous_eye,previous_fwd,previous_right,previous_up);
                        });
                        if_(defer,[&]{
                            UInt slot=compact_deferred_count->atomic(0u).fetch_add(1u);
                            if_(slot<compact_capacity,[&]{compact_deferred->write(slot,make_uint2(cluster,id));});
                        }).else_([&]{emit_compact_cluster(cluster,id,record.z);});
                    });
                });
            }
        }
    });
    auto compact_prepare=compile_compact([&](IndirectDispatchBufferVar args,Bool initial) {
        UInt total=compact_count->read(0u);
        Bool overflow=total>compact_capacity;
        if_(initial,[&]{
            UInt deferred_count=compact_deferred_count->read(0u);
            overflow=overflow|(deferred_count>compact_capacity);
            compact_recovery_count->write(0u,ite(overflow,0u,deferred_count));
        });
        compact_overflow->write(0u,cast<uint>(overflow));
        UInt offset=0u;
        for(auto b:range(32u)) {
            UInt count=compact_histogram->read(b);
            compact_work->write(b,offset);
            compact_cursor->write(b,0u);
            compact_args->write(b*4u,(b+1u)*12u);
            compact_args->write(b*4u+1u,ite(overflow,0u,count));
            // Encode the bucket number in firstVertex, not firstInstance:
            // works without indirect base-instance support.
            compact_args->write(b*4u+2u,b*384u);
            compact_args->write(b*4u+3u,0u);
            offset+=count;
        }
        set_indirect_linear64(args,ite(overflow,0u,total));
    });
    auto compact_scatter=compile_compact([&] {
        set_block_size(64u,1u,1u);
        UInt j=dispatch_id().x;
        UInt total=compact_count->read(0u);
        if_((compact_overflow->read(0u)!=0u)|(j>=total),[&]{return_();});
        UInt2 ref=compact_queue->read(j);
        UInt bucket=(raster_list->read(ref.x).z-1u)/4u;
        UInt slot=compact_work->read(bucket)+compact_cursor->atomic(bucket).fetch_add(1u);
        compact_work->write(32u+2u*slot,ref.x);
        compact_work->write(33u+2u*slot,ref.y);
    });
    auto compact_fallback_args=compile_compact([&] {
        UInt i=dispatch_id().x;
        if_(i>=raster_batch_count,[&]{return_();});
        UInt base=i*4u;
        Bool overflow=compact_overflow->read(0u)!=0u;
        for(auto j:range(4u)) {
            UInt value=raster_args->read(base+j);
            if_(j==1u,[&]{value=ite(overflow,value,0u);});
            compact_fallback->write(base+j,value);
        }
    });
    auto compact_recovery_args=compile_compact([&](IndirectDispatchBufferVar args) {
        set_indirect_linear64(args,compact_recovery_count->read(0u));
    });
    auto compact_recover=compile_compact([&](Float4 eye,Float4 fwd,Float4 right,Float4 up) {
        set_block_size(64u,1u,1u);
        UInt i=dispatch_id().x;
        if_(i>=compact_recovery_count->read(0u),[&]{return_();});
        UInt2 ref=compact_deferred->read(i);
        Float4 bound=dag_world_bound(compact_bounds->read(ref.x),ref.y);
        Bool keep=true;
        if_((bound.w>=0.f)&(bound.w<FLT_MAX),[&]{
            keep=!hidden_by_hzb(bound,eye,fwd,right,up);
        });
        if_(keep,[&]{emit_compact_cluster(ref.x,ref.y,raster_list->read(ref.x).z);});
        // Recovery output cannot overflow: it is a subset of a successfully
        // admitted deferred queue. Initial overflow already drew everything.
    });
    const auto compact_resources=std::tuple{compact_ranges,compact_bounds,compact_count,compact_histogram,
        compact_cursor,compact_queue,compact_work,compact_args,compact_fallback,compact_dispatch,
        compact_deferred_count,compact_recovery_count,compact_overflow,compact_deferred,compact_recovery_dispatch};
    if(compact_enabled)std::fprintf(stderr,"[basic] experimental compact raster capacity: %u visible clusters; overflow uses exact fallback\n",compact_capacity);
