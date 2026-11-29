cmake_minimum_required(VERSION 3.22.1)
project(znap_photonic LANGUAGES CXX)

add_library(znap_photonic SHARED
    znap_photonic.cpp
)

target_compile_options(znap_photonic PRIVATE
    -O3
    -ffast-math
    -fvisibility=hidden
)

find_library(jnigraphics-lib jnigraphics)
find_library(log-lib log)

target_link_libraries(znap_photonic
    ${jnigraphics-lib}
    ${log-lib}
)
