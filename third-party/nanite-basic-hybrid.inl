// Experimental hybrid visibility: small fully projectable triangle clusters
// are queued for a two-pass 32-bit compute raster. Keep software depth out
// of the hardware HZB until resolve; this only loses occlusion opportunities.
// Hardware handles voxel bricks, near-plane clusters and all queue overflow.
    const bool hybrid_enabled=compact_enabled&&env_enabled("NANITE_BASIC_HYBRID_RASTER");
    constexpr uint hybrid_limit=16384u;
    const uint hybrid_capacity=hybrid_enabled?std::min(hybrid_limit,compact_capacity):1u;
    auto hybrid_flags=scratch_buffer.operator()<uint>("hybrid_flags",hybrid_enabled?compact_capacity:1u);
    auto hybrid_count=scratch_buffer.operator()<uint>("hybrid_count",1u);
    auto hybrid_queue=scratch_buffer.operator()<uint2>("hybrid_queue",hybrid_capacity);
    // These frame outputs are not read until final resolve. The hardware
    // HZB reads the independent target image, so they can be reused here.
    auto hybrid_depth=vis.depth;
    auto hybrid_id=vis.id;
    auto hybrid_dispatch=scratch_indirect("hybrid_dispatch");






    auto hybrid_programs=acquire_basic_hybrid_programs(gpu,hybrid_enabled,width,height,
        persistent_instances,pages.packed_geometry);
    using HybridPrograms=typename decltype(hybrid_programs)::element_type;
    auto [hybrid_clear,hybrid_prepare,hybrid_raster,hybrid_resolve]=
        hybrid_programs?*hybrid_programs:HybridPrograms{};
    const auto hybrid_resources=std::tuple{hybrid_flags,hybrid_count,hybrid_queue,hybrid_depth,hybrid_id,hybrid_dispatch};
    if(hybrid_enabled)std::fprintf(stderr,"[basic-hybrid] software queue: %u small clusters, exact hardware overflow fallback\n",hybrid_capacity);
