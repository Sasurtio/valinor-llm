# Embed Valinor Monitor & Chat static assets into ui.cpp/ui.h.
#
# Asset provisioning priority:
#   1. Custom pre-built assets in tools/ui/dist (if supplied by the user)
#   2. Built-in Valinor Monitor & Direct Chat UI in tools/ui/valinor (default, offline, zero npm)

cmake_minimum_required(VERSION 3.18)

set(UI_SOURCE_DIR    "" CACHE STRING "UI source directory")
set(UI_BINARY_DIR    "" CACHE STRING "UI binary directory (to store generated files)")
set(LLAMA_SOURCE_DIR "" CACHE STRING "Project source root")
set(LLAMA_UI_GZIP    "" CACHE STRING "Apply gzip compression to assets to save bandwidth")

set(SRC_DIST_DIR    "${UI_SOURCE_DIR}/dist")
set(VALINOR_UI_DIR  "${UI_SOURCE_DIR}/valinor")
set(EMBED_STAMP     "${UI_BINARY_DIR}/.ui-embed.sha256")
set(UI_CPP          "${UI_BINARY_DIR}/ui.cpp")
set(UI_H            "${UI_BINARY_DIR}/ui.h")

function(mime_from_ext name out_var)
    string(FIND "${name}" "." ext REVERSE)
    if(ext GREATER -1)
        string(SUBSTRING "${name}" ${ext} -1 ext_full)
        string(SUBSTRING "${ext_full}" 1 -1 ext_str)
    else()
        set(ext_str "")
    endif()
    if(ext_str STREQUAL "html")
        set(m "text/html; charset=utf-8")
    elseif(ext_str STREQUAL "css")
        set(m "text/css; charset=utf-8")
    elseif(ext_str STREQUAL "js" OR ext_str STREQUAL "mjs")
        set(m "application/javascript; charset=utf-8")
    elseif(ext_str STREQUAL "json")
        set(m "application/json")
    elseif(ext_str STREQUAL "webmanifest")
        set(m "application/manifest+json")
    elseif(ext_str STREQUAL "svg")
        set(m "image/svg+xml")
    elseif(ext_str STREQUAL "png")
        set(m "image/png")
    elseif(ext_str STREQUAL "jpg" OR ext_str STREQUAL "jpeg")
        set(m "image/jpeg")
    elseif(ext_str STREQUAL "ico")
        set(m "image/x-icon")
    elseif(ext_str STREQUAL "woff")
        set(m "font/woff")
    elseif(ext_str STREQUAL "woff2")
        set(m "font/woff2")
    else()
        set(m "application/octet-stream")
    endif()
    set(${out_var} "${m}" PARENT_SCOPE)
endfunction()

function(emit_files dist_dir)
    set(UI_TEMPLATE_DIR "${LLAMA_SOURCE_DIR}/tools/ui")

    set(assets "")
    if(EXISTS "${dist_dir}/index.html")
        file(GLOB_RECURSE assets
            LIST_DIRECTORIES false
            RELATIVE "${dist_dir}"
            "${dist_dir}/*")
        list(FILTER assets EXCLUDE REGEX "^_gzip/")
        list(SORT assets)
    endif()

    if(LLAMA_UI_GZIP AND NOT DEFINED ENV{SOURCE_DATE_EPOCH})
        set(ENV{SOURCE_DATE_EPOCH} 0)
    endif()

    set(fp "${LLAMA_UI_GZIP}|$ENV{SOURCE_DATE_EPOCH}|${CMAKE_VERSION}|${dist_dir}\n")
    foreach(f ${assets})
        file(SHA256 "${dist_dir}/${f}" h)
        string(APPEND fp "${f} ${h}\n")
    endforeach()
    foreach(g
            "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
            "${UI_TEMPLATE_DIR}/ui.h.in"
            "${UI_TEMPLATE_DIR}/ui.cpp.in")
        file(SHA256 "${g}" h)
        string(APPEND fp "gen ${h}\n")
    endforeach()
    string(SHA256 fingerprint "${fp}")

    if(EXISTS "${EMBED_STAMP}" AND EXISTS "${UI_CPP}" AND EXISTS "${UI_H}")
        file(READ "${EMBED_STAMP}" fp_saved)
        string(STRIP "${fp_saved}" fp_saved)
        if(fp_saved STREQUAL "${fingerprint}")
            message(STATUS "UI: Valinor assets unchanged, skipping embedding")
            return()
        endif()
    endif()

    file(REMOVE "${EMBED_STAMP}")

    set(embed_dir "${dist_dir}")
    set(use_gzip FALSE)

    if(EXISTS "${dist_dir}/index.html")
        if(LLAMA_UI_GZIP)
            set(gzip_root "${UI_BINARY_DIR}/ui-gzip")
            set(gzip_dir  "${gzip_root}/_gzip")
            file(REMOVE_RECURSE "${gzip_root}")
            foreach(f IN LISTS assets)
                get_filename_component(asset_path "${dist_dir}/${f}" REALPATH)
                get_filename_component(dst_dir "${gzip_dir}/${f}" DIRECTORY)
                file(MAKE_DIRECTORY "${dst_dir}")
                file(ARCHIVE_CREATE
                    OUTPUT "${gzip_dir}/${f}"
                    PATHS "${asset_path}"
                    FORMAT raw
                    COMPRESSION GZip
                )
            endforeach()
            message(STATUS "UI: gzip compression applied (${gzip_dir})")
            set(embed_dir "${gzip_dir}")
            set(use_gzip TRUE)
        endif()
    endif()

    list(LENGTH assets n_assets)

    set(ASSET_ARRAYS "")
    set(ASSET_TABLE "")
    set(idx 0)

    foreach(f IN LISTS assets)
        file(READ "${embed_dir}/${f}" hex HEX)
        if(hex STREQUAL "")
            message(FATAL_ERROR "UI: empty file: ${embed_dir}/${f}")
        endif()

        string(REGEX REPLACE "(..)" "0x\\1," bytes "${hex}")
        file(SHA256 "${embed_dir}/${f}" etag)
        mime_from_ext("${f}" mime)

        string(APPEND ASSET_ARRAYS
            "static const unsigned char asset_${idx}[] = {${bytes}};\n")

        string(APPEND ASSET_TABLE
            "    { \"${f}\", asset_${idx}, sizeof(asset_${idx}), \"\\\"${etag}\\\"\", \"${mime}\" },\n")

        math(EXPR idx "${idx} + 1")
    endforeach()

    set(LLAMA_UI_HAS_ASSETS 0)
    if(n_assets GREATER 0)
        set(LLAMA_UI_HAS_ASSETS 1)
    endif()
    set(N_ASSETS "${n_assets}")
    set(USE_GZIP false)
    if(use_gzip)
        set(USE_GZIP true)
    endif()

    configure_file("${UI_TEMPLATE_DIR}/ui.h.in"   "${UI_H}"   @ONLY)
    configure_file("${UI_TEMPLATE_DIR}/ui.cpp.in" "${UI_CPP}" @ONLY)

    file(WRITE "${EMBED_STAMP}" "${fingerprint}")
    message(STATUS "UI: embedded ${n_assets} Valinor UI assets")
endfunction()

if(EXISTS "${SRC_DIST_DIR}/index.html")
    message(STATUS "UI: using custom pre-built assets from ${SRC_DIST_DIR}")
    emit_files("${SRC_DIST_DIR}")
elseif(EXISTS "${VALINOR_UI_DIR}/index.html")
    message(STATUS "UI: embedding built-in Valinor Monitor & Chat UI from ${VALINOR_UI_DIR}")
    emit_files("${VALINOR_UI_DIR}")
else()
    message(WARNING "UI: no assets found in ${VALINOR_UI_DIR} - building without embedded UI")
    emit_files("${VALINOR_UI_DIR}")
endif()
