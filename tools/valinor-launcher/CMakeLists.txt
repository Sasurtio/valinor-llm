if (NOT WIN32 AND NOT (UNIX AND NOT APPLE))
    return()
endif()

set(TARGET valinor-launcher)

# Stamp Git SHA and build timestamp for self-update tracking against main
find_package(Git QUIET)
set(VALINOR_GIT_SHA_VAL "unknown")
if (DEFINED VALINOR_GIT_SHA_OVERRIDE AND NOT "${VALINOR_GIT_SHA_OVERRIDE}" STREQUAL "")
    set(VALINOR_GIT_SHA_VAL "${VALINOR_GIT_SHA_OVERRIDE}")
elseif (GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        OUTPUT_VARIABLE _valinor_sha
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if (NOT "${_valinor_sha}" STREQUAL "")
        set(VALINOR_GIT_SHA_VAL "${_valinor_sha}")
    endif()
endif()
string(TIMESTAMP VALINOR_BUILD_DATE_VAL "%Y-%m-%dT%H:%M:%SZ" UTC)

# Embed Launcher Web UI assets (zero npm/Node)
set(LAUNCHER_ASSETS_CPP "${CMAKE_CURRENT_BINARY_DIR}/launcher-assets.cpp")
set(LAUNCHER_ASSETS_H   "${CMAKE_CURRENT_BINARY_DIR}/launcher-assets.h")

add_custom_target(valinor-launcher-assets ALL
    BYPRODUCTS ${LAUNCHER_ASSETS_CPP} ${LAUNCHER_ASSETS_H}
    COMMAND ${CMAKE_COMMAND}
        "-DLAUNCHER_WEB_DIR=${CMAKE_CURRENT_SOURCE_DIR}/web"
        "-DLAUNCHER_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        "-DLAUNCHER_TEMPLATE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        -P "${PROJECT_SOURCE_DIR}/scripts/launcher-assets.cmake"
    COMMENT "Embedding Valinor Launcher Web UI assets"
    VERBATIM
)
set_source_files_properties(${LAUNCHER_ASSETS_CPP} ${LAUNCHER_ASSETS_H} PROPERTIES GENERATED TRUE)

set(LAUNCHER_SOURCES
    valinor-launcher.cpp
    launcher-core.cpp
    launcher-core.h
    gguf-scanner.cpp
    gguf-scanner.h
    http-client.cpp
    http-client.h
    log-parser.cpp
    log-parser.h
    platform-dialogs.cpp
    platform-dialogs.h
    updater.cpp
    updater.h
    webview-host.h
    hw-monitor.h
    ${LAUNCHER_ASSETS_CPP}
    ${LAUNCHER_ASSETS_H}
)

if (WIN32)
    list(APPEND LAUNCHER_SOURCES hw-monitor.cpp webview-host-win.cpp valinor-launcher.rc)
    add_executable(${TARGET} WIN32 ${LAUNCHER_SOURCES})
else()
    # On Linux, compile valinor-autopilot.cpp + log.cpp directly against ggml-base ONLY
    # so valinor-launcher has ZERO DT_NEEDED on libggml-hip.so / libamdhip64.so.7 and can boot
    # cleanly on fresh Linux desktops to auto-download AMD ROCm 10.2.
    list(APPEND LAUNCHER_SOURCES
        hw-monitor-linux.cpp
        webview-host-linux.cpp
        autopilot-stubs-linux.cpp
        ${PROJECT_SOURCE_DIR}/common/valinor-autopilot.cpp
    )
    add_executable(${TARGET} ${LAUNCHER_SOURCES})
endif()

add_dependencies(${TARGET} valinor-launcher-assets)
install(TARGETS ${TARGET} RUNTIME)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${PROJECT_SOURCE_DIR}/common
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/vendor
)

target_compile_definitions(${TARGET} PRIVATE
    VALINOR_GIT_SHA="${VALINOR_GIT_SHA_VAL}"
    VALINOR_BUILD_DATE="${VALINOR_BUILD_DATE_VAL}"
)

if (DEFINED CMAKE_HIP_COMPILER_ROCM_ROOT AND NOT "${CMAKE_HIP_COMPILER_ROCM_ROOT}" STREQUAL "")
    target_compile_definitions(${TARGET} PRIVATE VALINOR_ROCM_HINT_ROOT="${CMAKE_HIP_COMPILER_ROCM_ROOT}")
elseif (DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    target_compile_definitions(${TARGET} PRIVATE VALINOR_ROCM_HINT_ROOT="$ENV{ROCM_PATH}")
endif()

target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (WIN32)
    target_compile_definitions(${TARGET} PRIVATE UNICODE _UNICODE)
    target_link_options(${TARGET} PRIVATE
        "LINKER:/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/valinor-launcher.manifest"
    )
    target_link_libraries(${TARGET} PRIVATE
        llama-common
        cpp-httplib
        vendor::nlohmann
        bcrypt
        comctl32
        comdlg32
        dwmapi
        gdi32
        ole32
        pdh
        shell32
        uxtheme
        winhttp
        ws2_32
        delayimp
    )
    if (BUILD_SHARED_LIBS)
        # Delay-load llama-common.dll so wWinMain can discover ROCm runtime DLL directories
        # and prepend them to PATH before ggml-hip.dll / amdhip64*.dll are resolved.
        target_link_options(${TARGET} PRIVATE "LINKER:/DELAYLOAD:llama-common.dll")
    endif()

    # Standalone zero-DLL Windows self-update swap & rollback helper
    add_executable(valinor-updater WIN32 valinor-updater.cpp valinor-launcher.rc)
    target_compile_definitions(valinor-updater PRIVATE UNICODE _UNICODE)
    target_compile_features(valinor-updater PRIVATE cxx_std_17)
    target_link_libraries(valinor-updater PRIVATE shell32)
    install(TARGETS valinor-updater RUNTIME)
else()
    target_link_libraries(${TARGET} PRIVATE
        ggml-base
        cpp-httplib
        vendor::nlohmann
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    set_target_properties(${TARGET} PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()
