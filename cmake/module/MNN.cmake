message(STATUS "--------------MNN--------------")

if (NOT DEFINED MNN_ROOT)
  message(FATAL_ERROR "Please set MNN_ROOT")
endif ()

if (NOT EXISTS ${MNN_ROOT})
  message(FATAL_ERROR "Cannot found directory ${MNN_ROOT}")
endif ()
if (NOT EXISTS ${MNN_ROOT}/include)
  message(FATAL_ERROR "Cannot found directory ${MNN_ROOT}/include")
endif ()

if (NOT EXISTS ${MNN_ROOT}/include/MNN/MNNDefine.h)
  message(FATAL_ERROR "Cannot found file ${MNN_ROOT}/include/MNN/MNNDefine.h")
endif ()

file(READ ${MNN_ROOT}/include/MNN/MNNDefine.h MNN_DEFINE_H_CONTENTS)
set(MNN_VERSION "unknown")
if (MNN_DEFINE_H_CONTENTS MATCHES "MNN_VERSION_MAJOR ([0-9]+)")
  set(MNN_VERSION_MAJOR "${CMAKE_MATCH_1}")
  if (MNN_DEFINE_H_CONTENTS MATCHES "MNN_VERSION_MINOR ([0-9]+)")
    set(MNN_VERSION_MINOR "${CMAKE_MATCH_1}")
  endif ()
  if (MNN_DEFINE_H_CONTENTS MATCHES "MNN_VERSION_PATCH ([0-9]+)")
    set(MNN_VERSION_PATCH "${CMAKE_MATCH_1}")
  endif ()
  set(MNN_VERSION "${MNN_VERSION_MAJOR}.${MNN_VERSION_MINOR}.${MNN_VERSION_PATCH}")
endif ()

find_library(MNN_LIBRARY NAMES MNN HINTS ${MNN_ROOT} PATH_SUFFIXES lib NO_DEFAULT_PATH)
if (NOT MNN_LIBRARY)
  message(FATAL_ERROR "Cannot found MNN library in ${MNN_ROOT}/lib")
endif ()

if(WIN32)
  find_file(MNN_RUNTIME NAMES MNN.dll HINTS "${MNN_ROOT}" PATH_SUFFIXES bin lib NO_DEFAULT_PATH)
endif()

if(WIN32 AND MNN_RUNTIME)
  add_library(MNN SHARED IMPORTED GLOBAL)
  set_target_properties(MNN PROPERTIES
      IMPORTED_LOCATION "${MNN_RUNTIME}"
      IMPORTED_IMPLIB "${MNN_LIBRARY}"
      INTERFACE_COMPILE_DEFINITIONS USING_MNN_DLL)
else()
  add_library(MNN UNKNOWN IMPORTED GLOBAL)
  set_target_properties(MNN PROPERTIES IMPORTED_LOCATION "${MNN_LIBRARY}")
endif()

set_target_properties(MNN PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES ${MNN_ROOT}/include
    )

message(STATUS "Found MNN Version ${MNN_VERSION} in ${MNN_ROOT}")

set(MNN_FOUND ON)
