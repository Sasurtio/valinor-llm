if (NOT WIN32)
    return()
endif()

set(TARGET valinor-launcher)

add_executable(${TARGET} WIN32
    valinor-launcher.cpp
    hw-monitor.cpp
    hw-monitor.h
    log-parser.cpp
    log-parser.h
)

install(TARGETS ${TARGET} RUNTIME)

target_compile_definitions(${TARGET} PRIVATE UNICODE _UNICODE)

target_link_options(${TARGET} PRIVATE
    "LINKER:/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/valinor-launcher.manifest"
)

target_link_libraries(${TARGET} PRIVATE
    llama-common
    comctl32
    comdlg32
    dwmapi
    gdi32
    ole32
    pdh
    shell32
    uxtheme
    delayimp
)

if (BUILD_SHARED_LIBS)
    # Delay-load llama-common.dll so wWinMain can discover ROCm runtime DLL directories
    # and prepend them to PATH before ggml-hip.dll / amdhip64*.dll are resolved.
    target_link_options(${TARGET} PRIVATE "LINKER:/DELAYLOAD:llama-common.dll")
endif()

if (DEFINED CMAKE_HIP_COMPILER_ROCM_ROOT AND NOT "${CMAKE_HIP_COMPILER_ROCM_ROOT}" STREQUAL "")
    target_compile_definitions(${TARGET} PRIVATE VALINOR_ROCM_HINT_ROOT="${CMAKE_HIP_COMPILER_ROCM_ROOT}")
elseif (DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    target_compile_definitions(${TARGET} PRIVATE VALINOR_ROCM_HINT_ROOT="$ENV{ROCM_PATH}")
endif()

target_compile_features(${TARGET} PRIVATE cxx_std_17)
