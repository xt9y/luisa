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


    #include "nanite-basic-hybrid.inl"
    auto compact_visibility_programs=acquire_basic_compact_visibility_programs(gpu,compact_enabled,
        width,height,mip_count,persistent_instances,voxel_selection,hybrid_enabled);
    using CompactVisibilityPrograms=typename decltype(compact_visibility_programs)::element_type;
    auto [compact_emit,compact_recover]=compact_visibility_programs?
        *compact_visibility_programs:CompactVisibilityPrograms{};







    const auto compact_resources=std::tuple{compact_ranges,compact_bounds,compact_count,compact_histogram,
        compact_cursor,compact_queue,compact_work,compact_args,compact_fallback,compact_dispatch,
        compact_deferred_count,compact_recovery_count,compact_overflow,compact_deferred,compact_recovery_dispatch};
    if(compact_enabled)std::fprintf(stderr,"[basic] experimental compact raster capacity: %u visible clusters; overflow uses exact fallback\n",compact_capacity);
