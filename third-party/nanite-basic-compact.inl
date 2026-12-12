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

    auto compact_programs=acquire_basic_compact_programs(gpu,compact_enabled);
    using CompactPrograms=typename decltype(compact_programs)::element_type;
    auto [compact_reset,compact_prepare,compact_scatter,compact_fallback_args,compact_recovery_args]=
        compact_programs?*compact_programs:CompactPrograms{};
    auto compile_compact=[&](auto &&fn) {
        using Shader=decltype(gpu.compile<1>(fn));
        if(compact_enabled)return gpu.compile<1>(fn);
        return Shader{};
    };

    #include "nanite-basic-hybrid.inl"
    auto emit_compact_cluster=[&](UInt cluster,UInt id,UInt triangles,Float4 bound,Float4 eye,Float4 fwd,Float4 right,Float4 up) {
        UInt slot=compact_count->atomic(0u).fetch_add(1u);
        if_(slot<compact_capacity,[&]{
            compact_queue->write(slot,make_uint2(cluster,id));
            Bool software=false;
            if(hybrid_enabled) {
                if_(hybrid_eligible(cluster,bound,eye,fwd,right,up)&(hybrid_count->read(0u)<hybrid_capacity),[&]{
                    UInt offset=hybrid_count->atomic(0u).fetch_add(1u);
                    if_(offset<hybrid_capacity,[&]{
                        hybrid_queue->write(offset,make_uint2(cluster,id));software=true;
                    });
                });
                hybrid_flags->write(slot,cast<uint>(software));
            }
            if_(!software,[&]{compact_histogram->atomic((triangles-1u)/4u).fetch_add(1u);});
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
                        }).else_([&]{emit_compact_cluster(cluster,id,record.z,bound,eye,fwd,right,up);});
                    });
                });
            }
        }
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
        if_(keep,[&]{emit_compact_cluster(ref.x,ref.y,raster_list->read(ref.x).z,bound,eye,fwd,right,up);});
        // Recovery output cannot overflow: it is a subset of a successfully
        // admitted deferred queue. Initial overflow already drew everything.
    });
    const auto compact_resources=std::tuple{compact_ranges,compact_bounds,compact_count,compact_histogram,
        compact_cursor,compact_queue,compact_work,compact_args,compact_fallback,compact_dispatch,
        compact_deferred_count,compact_recovery_count,compact_overflow,compact_deferred,compact_recovery_dispatch};
    if(compact_enabled)std::fprintf(stderr,"[basic] experimental compact raster capacity: %u visible clusters; overflow uses exact fallback\n",compact_capacity);
