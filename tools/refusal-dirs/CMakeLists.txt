set(TARGET llama-refusal-dirs)
add_executable(${TARGET} refusal-dirs.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
