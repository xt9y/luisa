#include <cbuild.h>
#include <stdio.h>

void build(C_Build *b)
{
    C_Target *app = c_executable(b, "luisa");

    // c_generate also registers its output as a compilation input.
    c_generate(app, "build/luisa-sdk/ready.cpp", "third-party/luisa.cmake",
               "cmake -P third-party/luisa.cmake");
    
    c_sources(app, "third-party/meshoptimizer/src/*.cpp");
    c_include(app, "third-party/meshoptimizer/src");

    c_sources(app, "sources/main.cpp");
    c_flag(app, "-std=c++20");
    c_flag(app, "-O3");
    c_define(app, "NANITE_DEBUG_TIMING=0");

    // The dependency SDK is always built in Release mode. Match its public
    // headers to the exported symbols, even for the cbuild debug profile.
    c_define(app, "NDEBUG");

    c_include(app, ".");
    c_include(app, "third-party");
    c_include(app, "build/luisa-sdk/include");
    c_include(app, "build/luisa-sdk/include/luisa/ext");
    c_include(app, "build/luisa-sdk/include/luisa/ext/xxHash");

    const char *defines[] = {
        "LUISA_ENABLE_DSL=1", "LUISA_ENABLE_XIR=1", "LUISA_USE_SYSTEM_STL=1",
        "FMT_USE_CONSTEVAL=0", "FMT_EXCEPTIONS=0", "FMT_HEADER_ONLY=1",
        "FMT_USE_NOEXCEPT=1", "SPDLOG_NO_EXCEPTIONS", "XXH_INLINE_ALL",
        "REPROC_SHARED", "REPROCXX_SHARED", "YYJSON_IMPORTS=1",
        "MARL_DLL=1", "MARL_USE_SYSTEM_STL=1", "LUISA_ENABLE_GUI=1"
    };
    for (size_t i = 0; i < sizeof(defines) / sizeof(*defines); ++i)
        c_define(app, defines[i]);

    const char *libs[] = {
        "luisa-dsl", "luisa-runtime", "luisa-ast", "luisa-xir",
        "luisa-core", "luisa-tile", "luisa-osl", "luisa-coro", "luisa-gui"
    };

#ifdef _WIN32
    c_define(app, "LUISA_PLATFORM_WINDOWS=1");
    c_define(app, "_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR");
    c_define(app, "_ITERATOR_DEBUG_LEVEL=0");
    c_define(app, "NOMINMAX");
    c_flag(app, "-fms-runtime-lib=dll");
    c_link_flag(app, "-fms-runtime-lib=dll");
    for (size_t i = 0; i < sizeof(libs) / sizeof(*libs); ++i)
    {
        char path[128];
        snprintf(path, sizeof(path), "build/luisa-sdk/lib/%s.lib", libs[i]);
        c_link_flag(app, path);
    }
#else
    c_define(app, "LUISA_PLATFORM_UNIX=1");
#ifdef __APPLE__
    c_define(app, "LUISA_PLATFORM_APPLE=1");
#endif
    c_link_flag(app, "-Lbuild/luisa-sdk/lib");
    for (size_t i = 0; i < sizeof(libs) / sizeof(*libs); ++i)
    {
        char flag[128];
        snprintf(flag, sizeof(flag), "-l%s", libs[i]);
        c_link_flag(app, flag);
    }
    // The native cbuild Unix linker uses CC, not necessarily a C++ driver.
#ifdef __APPLE__
    c_link_flag(app, "-lc++");
    c_link_flag(app, "-Wl,-rpath,@loader_path");
#else
    c_link_flag(app, "-lstdc++");
    c_link_flag(app, "-Wl,-rpath,$ORIGIN");
    c_link_flag(app, "-Wl,-rpath-link,build/luisa-sdk/lib");
    c_link_flag(app, "-pthread");
    c_link_flag(app, "-ldl");
#endif
#endif

    c_default_target(b, app);
}
