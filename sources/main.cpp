#include "luisa/core/basic_types.h"
#include "luisa/dsl/builtin.h"
#include "luisa/dsl/resource.h"
#include "sources/init.h"

#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <cstdio>
#include <exception>

typedef struct Shader {
    const char* name = nullptr;
    luisa::compute::Image<float> viewport_image;
    uint64_t viewport_texture;
    luisa::compute::Shader2D<luisa::compute::Image<float>> viewport_shader;
    
    auto dispatch()
    {
        return viewport_shader(viewport_image).dispatch(viewport_image.size());
    }

    auto unregister(luisa::compute::ImGuiWindow *&W)
    {
        if (viewport_texture != 0) W->unregister_texture(viewport_texture);
    }

} Shader;

namespace init 
{
    luisa::compute::Context *CONTEXT;
    luisa::compute::Device GPU;
    luisa::compute::Stream STREAM;
    luisa::compute::ImGuiWindow::Config CONFIG;
    luisa::compute::ImGuiWindow *WINDOW;
    
    static void luisa(char **argv) 
    {
        CONTEXT = new luisa::compute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(luisa::compute::StreamTag::GRAPHICS);

    }

    static void imgui() 
    {
        CONFIG.size = luisa::compute::make_uint2(1280u, 720u);
        CONFIG.vsync = true;
        CONFIG.resizable = true;
        CONFIG.dpi_aware = false;
        CONFIG.docking = false;
        CONFIG.multi_viewport = false;

        WINDOW = new luisa::compute::ImGuiWindow(
            GPU, STREAM, "Luisa", CONFIG
        );

        WINDOW->with_context([] {
            ImGui::GetIO().ConfigWindowsResizeFromEdges = true;
        });
    }
    
    template<typename F>
    static Shader shader(const char *name, F img_func)
    {
        luisa::compute::Image<float> image{};
        uint64_t text = 0;

        if (name != nullptr)
        {
            image = GPU.create_image<float>(
                luisa::compute::PixelStorage::BYTE4, 1280u, 720u
            );

            text = WINDOW->register_texture(
                image, luisa::compute::Sampler::linear_point_edge()
            );
        }
        else {
            image = WINDOW->framebuffer();
        }

        return Shader{
            .name = name,
            .viewport_image = std::move(image),
            .viewport_texture = text,
            .viewport_shader = GPU.compile<2>(img_func),
        };
    }
};

#define MAX_SHADER_COUNT 8
Shader SHADERS[MAX_SHADER_COUNT];

namespace renderer
{
    static void luisa(Shader shader) 
    {
        init::STREAM << shader.dispatch();
    }

    static void imgui() 
    {
        for (Shader shader : SHADERS) {
            if (shader.name != nullptr) {
                if (ImGui::Begin(shader.name))
                {
                    init::STREAM << shader.dispatch();
                    ImGui::Image(
                        static_cast<ImTextureID>(shader.viewport_texture),
                        ImGui::GetContentRegionAvail()
                    );
                } ImGui::End();
            }
        }

        ImGui::Begin("debug");
        ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
        ImGui::End();
    }
};


int main(int, char **argv)
{
    try
    {
        init::luisa(argv);
        init::imgui();

        SHADERS[1] = init::shader("shader1", [](luisa::compute::ImageFloat image) {
            auto uv =
                luisa::compute::make_float2(luisa::compute::dispatch_id().xy()) /
                luisa::compute::make_float2(luisa::compute::dispatch_size().xy());

            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(uv.x, uv.y, 0.2f, 1.f)
            );
        });

        SHADERS[2] = init::shader("shader2", [](luisa::compute::ImageFloat image) {
            auto uv =
                luisa::compute::make_float2(luisa::compute::dispatch_id().xy()) /
                luisa::compute::make_float2(luisa::compute::dispatch_size().xy());

            image.write(
                luisa::compute::dispatch_id().xy(),
                luisa::compute::make_float4(0.2f, uv.x, uv.y, 1.f)
            );
        });

        SHADERS[0] = init::shader(nullptr, [](luisa::compute::ImageFloat image){
            image.write(
                luisa::compute::dispatch_id().xy(), 
                luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f)
            );
        });

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            renderer::luisa(SHADERS[0]);
            renderer::imgui();

            init::WINDOW->render_frame();
        }
        init::STREAM << luisa::compute::synchronize();
        
        for (Shader shader : SHADERS) 
            shader.unregister(init::WINDOW);

        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
