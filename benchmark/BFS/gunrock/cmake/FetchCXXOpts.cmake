# include(FetchContent)
# set(FETCHCONTENT_QUIET ON)

# message(STATUS "Cloning External Project: CXXOPTS")
# get_filename_component(FC_BASE "${PROJECT_SOURCE_DIR}/externals"
#                 REALPATH BASE_DIR "${CMAKE_BINARY_DIR}")
# set(FETCHCONTENT_BASE_DIR ${FC_BASE})

# FetchContent_Declare(
#   # cxxopts
#   #   GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
#   #   GIT_TAG        v3.0.0
#   cxxopts
#   SOURCE_DIR ${PROJECT_SOURCE_DIR}/externals/cxxopts

# )

# FetchContent_GetProperties(cxxopts)
# if(NOT cxxopts_POPULATED)
#   FetchContent_Populate(
#     cxxopts
#   )
# endif()
# set(CXXOPTS_INCLUDE_DIR "${cxxopts_SOURCE_DIR}/include")
message(STATUS "Using local CXXOpts from ex/cxxopts-src")
set(CXXOPTS_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/externals/cxxopts-src/include")
