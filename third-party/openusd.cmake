cmake_minimum_required(VERSION 3.26)

get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(source "${root}/third-party/OpenUSD")
set(build "${root}/build/openusd-build")
set(downloads "${root}/build/openusd-src")
set(deps "${root}/build/openusd-deps")
set(sdk "${root}/build/openusd-sdk")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(options
    --no-python
    --no-imaging
    --no-tools
    --no-tests
    --no-examples
    --no-tutorials
    --no-usdValidation
    --no-usdview
    --no-materialx
    --no-openimageio
    --no-opencolorio
    --no-openvdb
    --no-ptex
    --no-vulkan
    --no-embree
    --no-alembic
    --no-draco
    --no-prman
    --onetbb
    --build-args
    "USD,-DPXR_BUILD_EXEC=OFF")

if(CMAKE_HOST_APPLE)
    # OpenUSD's build script defaults to signing on Apple Silicon and queries
    # xcodebuild for a signing identity. An ad-hoc identity works with CLT.
    list(APPEND options --codesign-id=- --no-imageio)
endif()

execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${source}/build_scripts/build_usd.py"
        ${options}
        --build "${build}"
        --src "${downloads}"
        --inst "${deps}"
        "${sdk}"
    WORKING_DIRECTORY "${root}/build"
    COMMAND_ERROR_IS_FATAL ANY)

if(NOT EXISTS "${sdk}/include/pxr/pxr.h")
    message(FATAL_ERROR "OpenUSD headers were not installed in ${sdk}")
endif()

file(GLOB usd_runtime_libraries
    "${sdk}/lib/*.dylib"
    "${sdk}/lib/*.so"
    "${sdk}/lib/*.so.*"
    "${sdk}/lib/*.dll"
    "${deps}/lib/*.dylib"
    "${deps}/lib/*.so"
    "${deps}/lib/*.so.*"
    "${deps}/lib/*.dll")
file(GLOB usd_runtime_binaries
    "${sdk}/bin/*.dll"
    "${deps}/bin/*.dll")

foreach(profile debug release)
    set(destination "${root}/build/${profile}")
    file(MAKE_DIRECTORY "${destination}")
    if(usd_runtime_libraries)
        file(COPY ${usd_runtime_libraries} DESTINATION "${destination}")
    endif()
    if(usd_runtime_binaries)
        file(COPY ${usd_runtime_binaries} DESTINATION "${destination}")
    endif()
    if(IS_DIRECTORY "${sdk}/lib/usd")
        file(COPY "${sdk}/lib/usd" DESTINATION "${destination}")
    endif()
endforeach()

file(WRITE "${sdk}/ready.cpp"
    "// Generated after the headless OpenUSD runtime is installed.\n"
    "static_assert(true, \"OpenUSD runtime ready\");\n")
