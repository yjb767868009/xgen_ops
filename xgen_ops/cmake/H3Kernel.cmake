include_guard(GLOBAL)
set(CMAKE_CXX_STANDARD 17)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
# Use importlib.util.find_spec instead of importing torch/torch_npu so Ascend
# driver init logs (e.g. DrvMngGetConsoleLogLevel) never pollute CMake paths.
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import importlib.util, os; spec = importlib.util.find_spec('torch'); assert spec and spec.origin; print(os.path.join(os.path.dirname(spec.origin), 'share', 'cmake'))"
                OUTPUT_VARIABLE TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE TORCH_STATUS)
if(NOT TORCH_STATUS EQUAL 0 OR "${TORCH_PREFIX}" STREQUAL "")
    message(FATAL_ERROR "Cannot locate torch with ${Python3_EXECUTABLE}")
endif()
find_package(Torch REQUIRED HINTS ${TORCH_PREFIX})
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import importlib.util, os; spec = importlib.util.find_spec('torch_npu'); assert spec and spec.origin; print(os.path.dirname(spec.origin))"
                OUTPUT_VARIABLE NPU_PATH OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE NPU_STATUS)
if(NOT NPU_STATUS EQUAL 0 OR "${NPU_PATH}" STREQUAL "")
    message(FATAL_ERROR "Cannot locate torch_npu with ${Python3_EXECUTABLE}")
endif()

# ASC compiles for an ISA, unlike ascendc.cmake's SKU-specific interface.
# Embed the validated profile for the host-side compatibility check.
if(DEFINED ENV{H3_NPU_ARCH} AND NOT "$ENV{H3_NPU_ARCH}" STREQUAL "dav-2201")
    message(FATAL_ERROR "H3 vector operators require dav-2201")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/../target.py" ${SOC_VERSION}
    OUTPUT_VARIABLE profile RESULT_VARIABLE status OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT status EQUAL 0 OR NOT profile MATCHES "H3_SOC=(Ascend910[A-Za-z0-9_-]+)$")
    message(FATAL_ERROR "Cannot validate H3 target with the selected CANN Toolkit")
endif()
set(H3_FUSION_SOC "${CMAKE_MATCH_1}")
message(STATUS "H3 fusion: ${H3_FUSION_SOC} / dav-2201")

function(h3_add_kernel target source)
    add_library(${target} SHARED ${source})
    target_include_directories(${target} PRIVATE ${TORCH_INCLUDE_DIRS} ${NPU_PATH}/include "$ENV{ASCEND_HOME_PATH}/include")
    target_link_directories(${target} PRIVATE ${NPU_PATH}/lib "$ENV{ASCEND_HOME_PATH}/lib64")
    target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES} torch_npu ascendcl ascendc_runtime tiling_api register platform unified_dlog dl m graph_base)
    target_compile_definitions(${target} PRIVATE H3_FUSION_SOC="${H3_FUSION_SOC}")
    target_compile_options(${target} PRIVATE ${TORCH_CXX_FLAGS} $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>)
endfunction()
