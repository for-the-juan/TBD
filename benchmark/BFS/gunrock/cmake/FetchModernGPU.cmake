# include(FetchContent)
# set(FETCHCONTENT_QUIET ON)

# message(STATUS "Cloning External Project: ModernGPU")
# get_filename_component(FC_BASE "${PROJECT_SOURCE_DIR}/externals"
#                 REALPATH BASE_DIR "${CMAKE_BINARY_DIR}")
# set(FETCHCONTENT_BASE_DIR ${FC_BASE})

# FetchContent_Declare(
#     # moderngpu
#     # GIT_REPOSITORY https://github.com/moderngpu/moderngpu.git
#     # GIT_TAG        master
#     moderngpu
#     SOURCE_DIR ${PROJECT_SOURCE_DIR}/externals/moderngpu
# )

# FetchContent_GetProperties(moderngpu)
# if(NOT moderngpu_POPULATED)
#   FetchContent_Populate(
#     moderngpu
#   )
# endif()
# set(MODERNGPU_INCLUDE_DIR "${moderngpu_SOURCE_DIR}/src")
message(STATUS "Using local MODERNGPU from ex/moderngpu-src")
set(MODERNGPU_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/externals/moderngpu-src/src")
