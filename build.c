#include <cbuild.h>
#include <stdio.h>

void build(C_Build *b)
{
    C_Target *app = c_executable(b, "luisa");

    // c_generate also registers its output as a compilation input.
    c_generate(app, "build/luisa-sdk/ready.cpp", "third-party/luisa.cmake",
               "cmake -P third-party/luisa.cmake");
    c_generate(app, "build/openusd-sdk/ready.cpp", "third-party/openusd.cmake",
               "cmake -P third-party/openusd.cmake");
    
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
    c_include(app, "build/openusd-sdk/include");
    c_include(app, "build/openusd-deps/include");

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
#ifndef _WIN32
        , "luisa-ext-glfw"
#endif
    };

#ifdef _WIN32
    c_define(app, "LUISA_PLATFORM_WINDOWS=1");
    c_define(app, "_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR");
    c_define(app, "_ITERATOR_DEBUG_LEVEL=0");
    c_define(app, "NOMINMAX");
    c_flag(app, "-fms-runtime-lib=dll");
    c_link_flag(app, "-fms-runtime-lib=dll");
    // Pass the system library name to lld-link, not as a local input file.
    c_link_flag(app, "-luser32");
    for (size_t i = 0; i < sizeof(libs) / sizeof(*libs); ++i)
    {
        char path[128];
        snprintf(path, sizeof(path), "build/luisa-sdk/lib/%s.lib", libs[i]);
        c_link_flag(app, path);
    }
    const char *usd_libs[] = {
        "usd_usdShade", "usd_usdGeom", "usd_usd", "usd_sdf", "usd_pcp",
        "usd_kind", "usd_ar", "usd_plug", "usd_js", "usd_gf", "usd_vt",
        "usd_tf", "usd_trace", "usd_work", "usd_ts"
    };
    for (size_t i = 0; i < sizeof(usd_libs) / sizeof(*usd_libs); ++i)
    {
        char path[160];
        snprintf(path, sizeof(path), "build/openusd-sdk/lib/%s.lib", usd_libs[i]);
        c_link_flag(app, path);
    }
    // oneTBB headers can emit /DEFAULTLIB:tbb12.lib. Explicit paths to
    // other import libraries do not add their directory to lld-link search.
    c_link_flag(app, "-Lbuild/openusd-deps/lib");
    c_link_flag(app, "-Lbuild/openusd-sdk/lib");
    c_link_flag(app, "build/openusd-deps/lib/tbb.lib");
    c_link_flag(app, "build/openusd-deps/lib/tbbmalloc.lib");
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
    c_link_flag(app, "-Lbuild/openusd-sdk/lib");
    c_link_flag(app, "-Lbuild/openusd-deps/lib");
    const char *usd_libs[] = {
        "usd_usdShade", "usd_usdGeom", "usd_usd", "usd_sdf", "usd_pcp",
        "usd_kind", "usd_ar", "usd_plug", "usd_js", "usd_gf", "usd_vt",
        "usd_tf", "usd_trace", "usd_work", "usd_ts"
    };
    for (size_t i = 0; i < sizeof(usd_libs) / sizeof(*usd_libs); ++i)
    {
        char flag[160];
        snprintf(flag, sizeof(flag), "-l%s", usd_libs[i]);
        c_link_flag(app, flag);
    }
    c_link_flag(app, "-ltbb");
    c_link_flag(app, "-ltbbmalloc");
    // The native cbuild Unix linker uses CC, not necessarily a C++ driver.
#ifdef __APPLE__
    c_link_flag(app, "-lc++");
    c_link_flag(app, "-Wl,-rpath,@loader_path");
    c_link_flag(app, "-Wl,-rpath,@loader_path/../openusd-sdk/lib");
#else
    c_link_flag(app, "-lstdc++");
    c_link_flag(app, "-Wl,-rpath,$ORIGIN");
    c_link_flag(app, "-Wl,-rpath-link,build/luisa-sdk/lib");
    c_link_flag(app, "-Wl,-rpath,$ORIGIN/../openusd-sdk/lib");
    c_link_flag(app, "-Wl,-rpath-link,build/openusd-sdk/lib");
    c_link_flag(app, "-pthread");
    c_link_flag(app, "-ldl");
#endif
#endif

    c_default_target(b, app);
}
