#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char **argv) {
    using namespace luisa::compute;
    try {
        const char *path=argc>1?argv[1]:std::getenv("LUISA_SCENE_PATH");
        if(!path||!*path)path="JungleRuins/USD/JungleRuins_Karma.usda";
        luisa::log_level_warning();
        Context context(argv[0]);
        auto gpu=device::create_device(context);
        auto stream=gpu.create_stream(StreamTag::GRAPHICS);
        ImGuiWindow::Config wc{};
        wc.size=make_uint2(1280u,720u);
        wc.vsync=false;wc.resizable=true;wc.dpi_aware=false;
        wc.docking=false;wc.multi_viewport=false;
        ImGuiWindow window(gpu,stream,"Luisa",wc);
        window.with_context([] { ImGui::GetIO().ConfigWindowsResizeFromEdges=true; });
        openusd::register_plugins(argv[0]);
        auto scene=model::load_scene(path);
        nanite_scene_info info{};
        model::check(nanite_get_scene_info(scene.get(),&info));
        auto config=nanite_default_config();
        std::unique_ptr<nanite_renderer,decltype(&nanite_destroy)> renderer(
            nanite_create(scene.get(),&gpu,&stream,&config),nanite_destroy);
        model::check(bool(renderer));
        scene.reset();
        Camera camera(info);
        const auto buffers=nanite_get_buffers(renderer.get());
        auto &ids=*static_cast<Buffer<uint32_t> *>(buffers.id);
        auto &clusters=*static_cast<Buffer<luisa::uint4> *>(buffers.clusters);
        auto &depth=*static_cast<Buffer<uint32_t> *>(buffers.depth);
        const char *mode=std::getenv("NANITE_PREVIEW_MODE");
        const bool depth_view=mode&&std::strcmp(mode,"depth")==0;
        auto image=gpu.create_image<float>(PixelStorage::BYTE4,buffers.width,buffers.height);
        auto clear=gpu.compile<2>([](ImageFloat target) {
            target.write(dispatch_id().xy(),make_float4(0.f,0.f,0.f,1.f));
        });
        auto preview=gpu.compile<2>([&](ImageFloat target) {
            UInt2 xy=dispatch_id().xy();
            UInt pixel=xy.y*buffers.width+xy.x;
            UInt id=ids->read(pixel);
            Float4 color=make_float4(.025f,.025f,.025f,1.f);
            if_(id!=NANITE_INVALID_ID,[&] {
                UInt index=id/NANITE_CLUSTER_TRIANGLES;
                if_(index<buffers.cluster_capacity,[&] {
                    if(depth_view) {
                        Float z=1.f/(1.f+max(as<float>(depth->read(pixel)),0.f));
                        color=make_float4(z,z,z,1.f);
                    } else {
                        UInt4 cluster=clusters->read(index);
                        UInt hash=cluster.x*0x9e3779b9u+cluster.y+1u;
                        hash^=hash>>16u;hash*=0x7feb352du;hash^=hash>>15u;
                        Float3 rgb=make_float3(cast<float>(hash&255u),
                            cast<float>((hash>>8u)&255u),cast<float>((hash>>16u)&255u))/255.f;
                        color=make_float4(rgb*.8f+.2f,1.f);
                    }
                });
            });
            target.write(xy,color);
        });
        const auto texture=window.register_texture(image,Sampler::linear_point_edge());
        struct Cleanup {
            ImGuiWindow &window; Stream &stream; uint64_t texture;
            ~Cleanup(){stream<<synchronize();window.unregister_texture(texture);}
        } cleanup{window,stream,texture};
        uint32_t frame=0,limit=0;
        if(auto *v=std::getenv("NANITE_BENCHMARK_FRAMES"))limit=uint32_t(std::strtoul(v,nullptr,10));
        while(!window.should_close()&&(!limit||frame<limit)) {
            window.prepare_frame();
            if(!limit)camera.update();
            auto view=camera.view();
            model::check(nanite_render(renderer.get(),&view));
            auto framebuffer=window.framebuffer();
            stream<<clear(framebuffer).dispatch(framebuffer.size());
            if(ImGui::Begin("Nanite")) {
                stream<<preview(image).dispatch(image.size());
                ImGui::Image(static_cast<ImTextureID>(texture),ImGui::GetContentRegionAvail());
            }
            ImGui::End();
            ImGui::Begin("Debug");
            ImGui::Text("%.1f FPS",ImGui::GetIO().Framerate);
            ImGui::Text("%zu clusters | %zu resident pages",info.clusters,info.pages);
            if(ImGui::SliderFloat("LOD",&config.lod_pixels,.5f,16.f))
                nanite_set_lod_pixels(renderer.get(),config.lod_pixels);
            ImGui::End();
            window.render_frame();
            ++frame;
        }
        return 0;
    } catch(const std::bad_alloc &) {
        std::fprintf(stderr,"Not enough free memory to load the complete model\n");
    } catch(const std::exception &e) {
        std::fprintf(stderr,"Error: %s\n",e.what());
    }
    return 1;
}
