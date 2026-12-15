cmake_minimum_required(VERSION 3.26)

get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(source "${root}/third-party/LuisaCompute")
set(binary "${root}/build/luisa")
set(sdk "${root}/build/luisa-sdk")
file(REMOVE "${sdk}/ready" "${sdk}/ready.cpp")

execute_process(
    COMMAND git submodule update --init --recursive
    WORKING_DIRECTORY "${root}"
    COMMAND_ERROR_IS_FATAL ANY)

# Keep the local ImGui texture heap within modest Vulkan descriptor limits.
set(gui_capacity_patch
    "${root}/third-party/luisa-imgui-bindless-capacity.patch")
execute_process(
    COMMAND git apply --check --reverse "${gui_capacity_patch}"
    WORKING_DIRECTORY "${source}"
    RESULT_VARIABLE gui_capacity_patch_already_applied
    OUTPUT_QUIET ERROR_QUIET)
if(NOT gui_capacity_patch_already_applied EQUAL 0)
    execute_process(
        COMMAND git apply "${gui_capacity_patch}"
        WORKING_DIRECTORY "${source}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()

set(nanite_vk_patch
    "${root}/third-party/luisa-nanite-vulkan.patch")
set(nanite_indexed_patch
    "${root}/third-party/luisa-nanite-indexed-indirect.patch")
# Check the incremental patch first because it modifies older patch hunks.
execute_process(
    COMMAND git apply --check --reverse "${nanite_indexed_patch}"
    WORKING_DIRECTORY "${source}"
    RESULT_VARIABLE nanite_indexed_patch_already_applied
    OUTPUT_QUIET ERROR_QUIET)
if(NOT nanite_indexed_patch_already_applied EQUAL 0)
    execute_process(
        COMMAND git apply --check --reverse "${nanite_vk_patch}"
        WORKING_DIRECTORY "${source}"
        RESULT_VARIABLE nanite_vk_patch_already_applied
        OUTPUT_QUIET ERROR_QUIET)
    if(NOT nanite_vk_patch_already_applied EQUAL 0)
        execute_process(
            COMMAND git apply "${nanite_vk_patch}"
            WORKING_DIRECTORY "${source}"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    execute_process(
        COMMAND git apply "${nanite_indexed_patch}"
        WORKING_DIRECTORY "${source}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()

# Separate from the existing indirect-draw patch so already-patched
# submodule worktrees can apply this correction without reverting local changes.
set(nanite_visibility_patch
    "${root}/third-party/luisa-nanite-visibility-preserve.patch")
execute_process(
    COMMAND git apply --check --reverse "${nanite_visibility_patch}"
    WORKING_DIRECTORY "${source}"
    RESULT_VARIABLE nanite_visibility_patch_already_applied
    OUTPUT_QUIET ERROR_QUIET)
if(NOT nanite_visibility_patch_already_applied EQUAL 0)
    # Migrate an existing SDK that already has the original RG32-only patch.
    # Fresh submodules instead receive the complete updated patch.
    set(visibility_source "${source}/src/backends/vk/raster_pipeline.cpp")
    file(READ "${visibility_source}" visibility_text)
    set(old_visibility "const bool preserve_visibility = a.format == VK_FORMAT_R32G32_UINT;")
    string(FIND "${visibility_text}" "${old_visibility}" old_visibility_offset)
    if(NOT old_visibility_offset EQUAL -1)
        string(REPLACE "${old_visibility}"
            "const bool preserve_visibility = a.format == VK_FORMAT_R32G32_UINT || a.format == VK_FORMAT_R32G32B32A32_UINT;"
            visibility_text "${visibility_text}")
        string(REPLACE "Nanite's R32G32_UINT visibility attachment is cleared by compute,"
            "Nanite's integer visibility attachment is cleared by compute,"
            visibility_text "${visibility_text}")
        file(WRITE "${visibility_source}" "${visibility_text}")
        execute_process(
            COMMAND git apply --check --reverse "${nanite_visibility_patch}"
            WORKING_DIRECTORY "${source}"
            COMMAND_ERROR_IS_FATAL ANY)
    else()
        execute_process(
            COMMAND git apply "${nanite_visibility_patch}"
            WORKING_DIRECTORY "${source}"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
endif()

# The memory-budget patch extends the atomic-capability hunk, so its
# presence must be checked first: the original atomic patch cannot be
# reverse-checked independently once the memory patch is installed.
set(nanite_atomic_patch "${root}/third-party/luisa-nanite-atomic-capability.patch")
set(memory_patch "${root}/third-party/luisa-nanite-memory-budget.patch")
execute_process(
    COMMAND git apply --check --reverse "${memory_patch}"
    WORKING_DIRECTORY "${source}"
    RESULT_VARIABLE memory_applied
    OUTPUT_QUIET ERROR_QUIET)
if(NOT memory_applied EQUAL 0)
    execute_process(
        COMMAND git apply --check --reverse "${nanite_atomic_patch}"
        WORKING_DIRECTORY "${source}"
        RESULT_VARIABLE nanite_atomic_patch_already_applied
        OUTPUT_QUIET ERROR_QUIET)
    if(NOT nanite_atomic_patch_already_applied EQUAL 0)
        execute_process(
            COMMAND git apply "${nanite_atomic_patch}"
            WORKING_DIRECTORY "${source}"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    execute_process(
        COMMAND git apply "${memory_patch}"
        WORKING_DIRECTORY "${source}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()

set(options
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX=${sdk}
    -DCMAKE_INSTALL_LIBDIR=lib
    -DCMAKE_INSTALL_BINDIR=bin
    -DLUISA_COMPUTE_ENABLE_VULKAN=ON
    -DLUISA_COMPUTE_ENABLE_DSL=ON
    -DLUISA_COMPUTE_ENABLE_GUI=ON
    -DLUISA_COMPUTE_ENABLE_VK_XIR_SPIRV=ON
    -DLUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV=OFF
    -DLUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY=OFF
    -DLUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES=OFF
    -DLUISA_COMPUTE_USE_SYSTEM_LIBS=OFF
    -DLUISA_COMPUTE_USE_SYSTEM_STL=ON
    -DLUISA_COMPUTE_USE_SYSTEM_GLFW=OFF
    -DLUISA_COMPUTE_BUILD_TESTS=OFF
    -DLUISA_COMPUTE_BUILD_IOS_LINK_TESTS=OFF)

foreach(feature DX METAL METAL4 CUDA HIP FALLBACK SIMD REMOTE CLANG_CXX
                DXIL_BUILDER VK_CUDA_INTEROP DX_CUDA_INTEROP
                CUDA_EXT_LCUB WAYLAND)
    list(APPEND options -DLUISA_COMPUTE_ENABLE_${feature}=OFF)
endforeach()

if(CMAKE_HOST_APPLE)
    # LuisaCompute gates VK_MVK_macos_surface on this Vulkan platform define,
    # but its CMake configuration does not add the define on macOS.
    list(APPEND options
        -DCMAKE_CXX_FLAGS=-DVK_USE_PLATFORM_MACOS_MVK=1)
endif()

if(CMAKE_HOST_WIN32)
    # cbuild uses a GNU-style compiler driver; use clang with the MSVC ABI.
    list(APPEND options
        -DCMAKE_C_COMPILER=clang
        -DCMAKE_CXX_COMPILER=clang++
        -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL)
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${source}" -B "${binary}" -G Ninja ${options}
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${binary}" --config Release
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${binary}" --config Release
    COMMAND_ERROR_IS_FATAL ANY)

# Context discovers backend modules relative to the application executable.
foreach(profile debug release)
    set(destination "${root}/build/${profile}")
    file(MAKE_DIRECTORY "${destination}")
    if(IS_DIRECTORY "${sdk}/bin")
        file(COPY "${sdk}/bin/" DESTINATION "${destination}")
    endif()
    if(NOT CMAKE_HOST_WIN32)
        file(COPY "${sdk}/lib/" DESTINATION "${destination}"
             FILES_MATCHING PATTERN "*.so" PATTERN "*.so.*" PATTERN "*.dylib")
    endif()
endforeach()

# CMake MODULE libraries on macOS normally use .so, not .dylib.
# Validate the fresh install instead of assuming the module suffix.
if(CMAKE_HOST_WIN32)
    set(backend_names luisa-backend-vk.dll)
elseif(CMAKE_HOST_APPLE)
    set(backend_names libluisa-backend-vk.so libluisa-backend-vk.dylib)
else()
    set(backend_names libluisa-backend-vk.so)
endif()

set(backend "")
foreach(name IN LISTS backend_names)
    foreach(directory "${sdk}/bin" "${sdk}/lib")
        if(EXISTS "${directory}/${name}")
            set(backend "${directory}/${name}")
            break()
        endif()
    endforeach()
    if(backend)
        break()
    endif()
endforeach()

if(NOT backend)
    message(FATAL_ERROR
        "Vulkan backend was not installed in ${sdk}/bin or ${sdk}/lib (expected one of: ${backend_names})")
endif()

message(STATUS "Vulkan backend installed: ${backend}")

file(WRITE "${sdk}/ready.cpp"
    "// Generated after the Vulkan SDK is installed.\n"
    "static_assert(true, \"LuisaCompute Vulkan SDK ready\");\n")
