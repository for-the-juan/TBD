# # begin /* Set the application name. */
# set(APPLICATION_NAME bfs)
# # end /* Set the application name. */

# # begin /* Add CUDA executables */
# add_executable(${APPLICATION_NAME})

# set(SOURCE_LIST 
#     ${APPLICATION_NAME}.cu
# )

# target_sources(${APPLICATION_NAME} PRIVATE ${SOURCE_LIST})
# target_link_libraries(${APPLICATION_NAME} PRIVATE essentials)
# get_target_property(ESSENTIALS_ARCHITECTURES essentials CUDA_ARCHITECTURES)
# set_target_properties(${APPLICATION_NAME} 
#     PROPERTIES 
#         CUDA_ARCHITECTURES ${ESSENTIALS_ARCHITECTURES}
# ) # XXX: Find a better way to inherit essentials properties.

# message(STATUS "Example Added: ${APPLICATION_NAME}")
# # end /* Add CUDA executables */

set(BFS_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/bfs.cu)

# === 1. Perf version ===
add_executable(bfs_perf)
target_sources(bfs_perf PRIVATE ${BFS_SOURCE})
target_link_libraries(bfs_perf PRIVATE essentials)
get_target_property(ESSENTIALS_ARCHITECTURES essentials CUDA_ARCHITECTURES)
set_target_properties(bfs_perf
    PROPERTIES
        CUDA_ARCHITECTURES ${ESSENTIALS_ARCHITECTURES}
)
message(STATUS "Example Added: bfs_perf")

# === 2. Power version ===
add_executable(bfs_power)
target_sources(bfs_power PRIVATE ${BFS_SOURCE})
target_link_libraries(bfs_power PRIVATE essentials)
target_compile_definitions(bfs_power PRIVATE POWER)  # <-- 重点：添加-DPOWER
set_target_properties(bfs_power
    PROPERTIES
        CUDA_ARCHITECTURES ${ESSENTIALS_ARCHITECTURES}
)
message(STATUS "Example Added: bfs_power")