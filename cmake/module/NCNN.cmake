message(STATUS "--------------ncnn--------------")

if (NOT DEFINED NCNN_ROOT)
  message(FATAL_ERROR "Please set NCNN_ROOT")
endif ()

if (NOT EXISTS ${NCNN_ROOT})
  message(FATAL_ERROR "Cannot found directory ${NCNN_ROOT}")
endif ()
if (NOT EXISTS ${NCNN_ROOT}/include)
  message(FATAL_ERROR "Cannot found directory ${NCNN_ROOT}/include")
endif ()

if (NOT EXISTS ${NCNN_ROOT}/include/ncnn/platform.h)
  message(FATAL_ERROR "Cannot found file ${NCNN_ROOT}/include/ncnn/platform.h")
endif ()

file(READ ${NCNN_ROOT}/include/ncnn/platform.h NCNN_PLATFORM_H)
# read ncnn version, format is NCNN_VERSION_STRING "1.0.20230023"
string(REGEX MATCH "NCNN_VERSION_STRING \"([0-9]+\\.[0-9]+\\.[0-9]+)\"" NCNN_VERSION_STRING ${NCNN_PLATFORM_H})
string(REGEX REPLACE "NCNN_VERSION_STRING \"([0-9]+\\.[0-9]+\\.[0-9]+)\"" "\\1" NCNN_VERSION ${NCNN_VERSION_STRING})
if (NOT NCNN_VERSION)
  set(NCNN_VERSION "unknown")
endif ()

if (POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif ()
set(CMAKE_FIND_ROOT_PATH ${CMAKE_FIND_ROOT_PATH} ${NCNN_ROOT})
find_package(ncnn REQUIRED PATHS ${NCNN_ROOT})

if (NOT ncnn_FOUND)
  message(FATAL_ERROR "Cannot found ncnn")
endif ()

message(STATUS "Found ncnn Version ${NCNN_VERSION} in ${NCNN_ROOT}")