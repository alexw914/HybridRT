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
if (NCNN_PLATFORM_H MATCHES "NCNN_VERSION_STRING \"([0-9]+\\.[0-9]+\\.[0-9]+)\"")
  set(NCNN_VERSION "${CMAKE_MATCH_1}")
else ()
  set(NCNN_VERSION "unknown")
endif ()

if (POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif ()
set(CMAKE_FIND_ROOT_PATH ${CMAKE_FIND_ROOT_PATH} ${NCNN_ROOT})
find_package(ncnn REQUIRED PATHS ${NCNN_ROOT})

message(STATUS "Found ncnn Version ${NCNN_VERSION} in ${NCNN_ROOT}")