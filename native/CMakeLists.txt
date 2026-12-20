# The C++ aligner on its own, without Android. Python does not need this file: nla/app.py compiles the library by itself.
#   cmake -S native -B build/native && cmake --build build/native
cmake_minimum_required(VERSION 3.16)
project(neri_lyric_alignment CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(
    neri_lyricalign
    STATIC
    lyricalign/neri_lyricalign_ctc.cpp
    lyricalign/neri_lyricalign_mel.cpp
    lyricalign/neri_lyricalign_pron.cpp
    lyricalign/neri_lyricalign_resampler.cpp
    lyricalign/neri_lyricalign_session.cpp
    lyricalign/neri_lyricalign_song.cpp
    lyricalign/neri_lyricalign_words.cpp
    vocalsep/neri_vocalsep_fft.cpp
)
target_include_directories(neri_lyricalign PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
# Aligning is dynamic programming over tens of thousands of frames times thousands of states, so even debug builds are optimised and the inner loops vectorised
target_compile_options(neri_lyricalign PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/O2;/utf-8,-O3;-Wall;-Wextra>)

add_library(neri_lyricalign_c SHARED shim.cc)
target_link_libraries(neri_lyricalign_c PRIVATE neri_lyricalign)
