include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

function(ve_archive_url filename remote_url output)
  set(bundled "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../third_party/distfiles/${filename}")
  if(VE_ARCHIVE_DIR)
    set(path "${VE_ARCHIVE_DIR}/${filename}")
    if(NOT EXISTS "${path}")
      message(FATAL_ERROR "Pinned dependency archive missing: ${path}")
    endif()
    set(${output} "${path}" PARENT_SCOPE)
    message(STATUS "Dependency ${filename}: explicit local archive")
  elseif(EXISTS "${bundled}")
    set(${output} "${bundled}" PARENT_SCOPE)
    message(STATUS "Dependency ${filename}: bundled local archive")
  else()
    set(${output} "${remote_url}" PARENT_SCOPE)
    message(STATUS "Dependency ${filename}: upstream HTTPS archive")
  endif()
endfunction()

if(VE_USE_SYSTEM_DEPS)
  find_package(Eigen3 3.4 CONFIG REQUIRED)
  if(BUILD_TESTING)
    find_package(GTest CONFIG REQUIRED)
  endif()
  message(STATUS "Using installed CMake packages: Eigen3 ${Eigen3_VERSION}, GTest ${GTest_VERSION}")
  return()
endif()

ve_archive_url(eigen-3.4.0.tar.gz
  "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz" eigen_url)
# The core only consumes Eigen headers. Do not configure its BLAS, examples or tests.
FetchContent_Declare(ve_eigen
  URL "${eigen_url}"
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  TLS_VERIFY ON
  SOURCE_SUBDIR Eigen/src/Core)
FetchContent_MakeAvailable(ve_eigen)
if(MSVC)
  include("${CMAKE_CURRENT_LIST_DIR}/EigenCxx17.cmake")
endif()
add_library(ve_eigen_headers INTERFACE)
target_include_directories(ve_eigen_headers INTERFACE "$<BUILD_INTERFACE:${ve_eigen_SOURCE_DIR}>")
add_library(Eigen3::Eigen ALIAS ve_eigen_headers)
message(STATUS "Eigen 3.4.0 | header-only | SHA-256 pinned")

if(BUILD_TESTING)
  ve_archive_url(googletest-1.15.2.tar.gz
    "https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.15.2" gtest_url)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL "${gtest_url}"
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    TLS_VERIFY ON)
  FetchContent_MakeAvailable(googletest)
  message(STATUS "GoogleTest 1.15.2 | gtest + gtest_main | SHA-256 pinned")
endif()
