// Experimental GPU-generated cluster submission. Keep exact draw fallback
// until measured on both native Vulkan and MoltenVK.
    const bool compact_enabled=culling&&env_enabled("NANITE_BASIC_COMPACT_RASTER")&&
        scene.basic_local_cluster_bounds.size()==records.size()&&
        max_compact_candidates<=uint64_t(INVALID)&&raster_batch_count<=65535u;
    const uint compact_capacity=compact_enabled?
        std::max(1u,std::min(config.visible_cluster_capacity,262144u)):1u;
    auto compact_ranges=upload(gpu,upload_stream,compact_enabled?raster_batch_ranges_cpu:std::vector<uint2>{});
    auto compact_bounds=upload(gpu,upload_stream,compact_enabled?scene.basic_local_cluster_bounds:std::vector<float4>{});
    auto compact_count=gpu.create_buffer<uint>(1u);
    auto compact_histogram=gpu.create_buffer<uint>(32u);
    auto compact_cursor=gpu.create_buffer<uint>(32u);
    auto compact_queue=gpu.create_buffer<uint2>(compact_capacity);
    // Header stores 32 bucket offsets, then two words per visible cluster.
    auto compact_work=gpu.create_buffer<uint>(32u+2u*compact_capacity);
    auto compact_args=gpu.create_buffer<uint>(128u);
    auto compact_fallback=gpu.create_buffer<uint>(compact_enabled?raster_batch_count*4u:1u);
    auto compact_dispatch=gpu.create_indirect_dispatch_buffer(1u);
    auto compact_shader=compact_enabled?
        create_hardware_raster_shader(gpu,false,true,voxel_selection,true,pages.packed_geometry,persistent_instances):
        std::shared_ptr<NativeRasterShader>{};

    auto compact_reset=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        if_(i==0u,[&]{compact_count->write(0u,0u);});
        if_(i<32u,[&]{compact_histogram->write(i,0u);compact_cursor->write(i,0u);});
    });
    auto compact_emit=gpu.compile<1>([&](Float4 eye,Float4 fwd,Float4 right,Float4 up,
        Float4 volume_center,Float4 volume_inv,Bool current_hzb) {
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
                        UInt slot=compact_count->atomic(0u).fetch_add(1u);
                        if_(slot<compact_capacity,[&]{
                            compact_queue->write(slot,make_uint2(cluster,id));
                            UInt bin=(record.z-1u)/4u;
                            compact_histogram->atomic(bin).fetch_add(1u);
                        });
                    });
                });
            }
        }
    });
    auto compact_prepare=gpu.compile<1>([&](IndirectDispatchBufferVar args) {
        UInt total=compact_count->read(0u);
        Bool overflow=total>compact_capacity;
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
    auto compact_scatter=gpu.compile<1>([&] {
        set_block_size(64u,1u,1u);
        UInt j=dispatch_id().x;
        UInt total=compact_count->read(0u);
        if_((total>compact_capacity)|(j>=total),[&]{return_();});
        UInt2 ref=compact_queue->read(j);
        UInt bucket=(raster_list->read(ref.x).z-1u)/4u;
        UInt slot=compact_work->read(bucket)+compact_cursor->atomic(bucket).fetch_add(1u);
        compact_work->write(32u+2u*slot,ref.x);
        compact_work->write(33u+2u*slot,ref.y);
    });
    auto compact_fallback_args=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        if_(i>=raster_batch_count,[&]{return_();});
        UInt base=i*4u;
        Bool overflow=compact_count->read(0u)>compact_capacity;
        for(auto j:range(4u)) {
            UInt value=raster_args->read(base+j);
            if_(j==1u,[&]{value=ite(overflow,value,0u);});
            compact_fallback->write(base+j,value);
        }
    });
    const auto compact_resources=std::tuple{compact_ranges,compact_bounds,compact_count,compact_histogram,
        compact_cursor,compact_queue,compact_work,compact_args,compact_fallback,compact_dispatch};
    if(compact_enabled)std::fprintf(stderr,"[basic] experimental compact raster capacity: %u visible clusters; overflow uses exact fallback\n",compact_capacity);
