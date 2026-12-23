# Embed Valinor Launcher web UI static assets (HTML/CSS/JS/SVG) into C++ at build time.
# Zero npm, zero Node.js, zero network dependencies.

cmake_minimum_required(VERSION 3.18)

set(LAUNCHER_WEB_DIR    "" CACHE STRING "Launcher web source directory")
set(LAUNCHER_BINARY_DIR "" CACHE STRING "Launcher binary output directory")
set(LAUNCHER_TEMPLATE_DIR "" CACHE STRING "Template directory")

set(OUT_H     "${LAUNCHER_BINARY_DIR}/launcher-assets.h")
set(OUT_CPP   "${LAUNCHER_BINARY_DIR}/launcher-assets.cpp")
set(STAMP     "${LAUNCHER_BINARY_DIR}/.launcher-assets.sha256")

file(GLOB_RECURSE assets
    LIST_DIRECTORIES false
    RELATIVE "${LAUNCHER_WEB_DIR}"
    "${LAUNCHER_WEB_DIR}/*")
list(SORT assets)

set(fp "${CMAKE_VERSION}|${LAUNCHER_WEB_DIR}\n")
foreach(f ${assets})
    file(SHA256 "${LAUNCHER_WEB_DIR}/${f}" h)
    string(APPEND fp "${f} ${h}\n")
endforeach()
foreach(t "${CMAKE_CURRENT_LIST_FILE}"
          "${LAUNCHER_TEMPLATE_DIR}/launcher-assets.h.in"
          "${LAUNCHER_TEMPLATE_DIR}/launcher-assets.cpp.in")
    file(SHA256 "${t}" h)
    string(APPEND fp "t ${h}\n")
endforeach()
string(SHA256 fingerprint "${fp}")

if(EXISTS "${STAMP}" AND EXISTS "${OUT_H}" AND EXISTS "${OUT_CPP}")
    file(READ "${STAMP}" old_fp)
    string(STRIP "${old_fp}" old_fp)
    if(old_fp STREQUAL "${fingerprint}")
        return()
    endif()
endif()

function(mime_type name out_var)
    string(FIND "${name}" "." dot REVERSE)
    set(ext "")
    if(dot GREATER -1)
        math(EXPR p "${dot} + 1")
        string(SUBSTRING "${name}" ${p} -1 ext)
    endif()
    if(ext STREQUAL "html")
        set(m "text/html; charset=utf-8")
    elseif(ext STREQUAL "css")
        set(m "text/css; charset=utf-8")
    elseif(ext STREQUAL "js")
        set(m "application/javascript; charset=utf-8")
    elseif(ext STREQUAL "svg")
        set(m "image/svg+xml")
    elseif(ext STREQUAL "json")
        set(m "application/json")
    else()
        set(m "application/octet-stream")
    endif()
    set(${out_var} "${m}" PARENT_SCOPE)
endfunction()

set(ASSET_ARRAYS "")
set(ASSET_ENTRIES "")
set(idx 0)

foreach(f IN LISTS assets)
    file(READ "${LAUNCHER_WEB_DIR}/${f}" hex_data HEX)
    string(LENGTH "${hex_data}" hex_len)
    math(EXPR byte_len "${hex_len} / 2")

    # Convert hex pairs to C byte array
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," c_bytes "${hex_data}")
    string(APPEND ASSET_ARRAYS "static const unsigned char asset_data_${idx}[] = {\n${c_bytes}0x00\n};\n")

    mime_type("${f}" mime)
    string(REPLACE "\\" "/" web_path "${f}")
    string(APPEND ASSET_ENTRIES "    { \"/${web_path}\", \"${mime}\", asset_data_${idx}, ${byte_len} },\n")
    math(EXPR idx "${idx} + 1")
endforeach()

set(LAUNCHER_ASSET_ARRAYS "${ASSET_ARRAYS}")
set(LAUNCHER_ASSET_ENTRIES "${ASSET_ENTRIES}")
set(LAUNCHER_ASSET_COUNT "${idx}")

configure_file("${LAUNCHER_TEMPLATE_DIR}/launcher-assets.h.in" "${OUT_H}" @ONLY)
configure_file("${LAUNCHER_TEMPLATE_DIR}/launcher-assets.cpp.in" "${OUT_CPP}" @ONLY)
file(WRITE "${STAMP}" "${fingerprint}\n")
