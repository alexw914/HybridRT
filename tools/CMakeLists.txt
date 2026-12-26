set(HYBRIDRT_TOOLS_OUTPUT_DIR "${PROJECT_SOURCE_DIR}/build/tools"
    CACHE PATH "Output directory for command-line tools")

function(hybridrt_add_tool target output_name source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE hrt::hybridrt kitzoo::core kitzoo::log kitzoo::os ${ARGN})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME ${output_name} RUNTIME_OUTPUT_DIRECTORY
                                                                          ${HYBRIDRT_TOOLS_OUTPUT_DIR})
    hybridrt_apply_warnings(${target})
    hybridrt_deploy_runtime(${target})
endfunction()

hybridrt_add_tool(hrt_compress hrt-compress hrt_compress.cpp)
hybridrt_add_tool(hrt_model_bench hrt-model-bench hrt_model_bench.cpp kitzoo::time)

if(TARGET opencv_imgcodecs)
    hybridrt_add_tool(hrt_validate hrt-validate hrt_validate.cpp kitzoo::thread kitzoo::time opencv_imgcodecs)
    hybridrt_add_tool(hrt_ocr hrt-ocr hrt_ocr.cpp kitzoo::time opencv_imgcodecs)
endif()

if(HYBRIDRT_INSTALL)
    include(GNUInstallDirs)
    install(TARGETS hrt_compress hrt_model_bench RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    if(TARGET hrt_validate)
        install(TARGETS hrt_validate hrt_ocr RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    endif()
endif()
