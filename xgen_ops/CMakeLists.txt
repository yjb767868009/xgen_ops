cmake_minimum_required(VERSION 3.20)
find_package(ASC REQUIRED)
project(h3_fusion LANGUAGES ASC CXX)
include(cmake/H3Kernel.cmake)
foreach(component f1b f2a f2_nq2 f3 f4 f4_preprocess f4_merge_quant)
    add_subdirectory(${component} EXCLUDE_FROM_ALL)
endforeach()

add_custom_target(h3_fusion ALL DEPENDS
    h3_swiglu_quant_reuse h3_gate_residual h3_norm_affine_quant2_cached
    h3_partial_rope h3_phaa_layout_v2 h3_phaa_preprocess_v2 h3_merge_quant_v2)
