include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
if(VE_USE_SYSTEM_DEPS)
  find_package(yaml-cpp CONFIG REQUIRED)
else()
  ve_archive_url(yaml-cpp-0.8.0.tar.gz
    "https://codeload.github.com/jbeder/yaml-cpp/tar.gz/refs/tags/0.8.0" yaml_url)
  FetchContent_Declare(ve_yaml URL "${yaml_url}" TLS_VERIFY ON
    URL_HASH SHA256=fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16
    SOURCE_SUBDIR include/yaml-cpp)
  FetchContent_MakeAvailable(ve_yaml)
  # The sealed archive's core library is src/*.cpp; contrib and CLI are separate upstream.
  file(GLOB ve_yaml_sources "${ve_yaml_SOURCE_DIR}/src/*.cpp")
  add_library(vision_yaml STATIC ${ve_yaml_sources})
  target_compile_definitions(vision_yaml PUBLIC YAML_CPP_STATIC_DEFINE PRIVATE YAML_CPP_NO_CONTRIB)
  target_include_directories(vision_yaml PUBLIC "${ve_yaml_SOURCE_DIR}/include" PRIVATE "${ve_yaml_SOURCE_DIR}/src")
  add_library(yaml-cpp::yaml-cpp ALIAS vision_yaml)
endif()
ve_archive_url(lodepng-7b2893e.tar.gz
  "https://codeload.github.com/lvandeve/lodepng/tar.gz/7b2893e35891c0c85bee5595caafaf3c2044b409" png_url)
FetchContent_Declare(ve_png URL "${png_url}" TLS_VERIFY ON
  URL_HASH SHA256=e0b571062acdbe187fd4e8b0ff46f6e7d1b634457ff1a4b383aaac4c78bfd59b
  SOURCE_SUBDIR disabled)
FetchContent_MakeAvailable(ve_png)
add_library(vision_png STATIC "${ve_png_SOURCE_DIR}/lodepng.cpp")
target_include_directories(vision_png PUBLIC "${ve_png_SOURCE_DIR}")

add_library(vision_pointcloud STATIC src/pointcloud/geometry.cpp src/pointcloud/rgbd.cpp
  src/pointcloud/spatial.cpp src/pointcloud/config.cpp src/pointcloud/pipeline.cpp)
add_library(VisionEngine::pointcloud ALIAS vision_pointcloud)
target_link_libraries(vision_pointcloud PUBLIC VisionEngine::core PRIVATE yaml-cpp::yaml-cpp)
ve_enable_warnings(vision_pointcloud)

add_library(vision_bop STATIC src/io/bop.cpp src/io/mesh.cpp)
add_library(VisionEngine::bop ALIAS vision_bop)
target_link_libraries(vision_bop PUBLIC VisionEngine::pointcloud PRIVATE vision_png yaml-cpp::yaml-cpp)
ve_enable_warnings(vision_bop)
add_executable(run_vision_pipeline apps/run_vision_pipeline.cpp)
target_link_libraries(run_vision_pipeline PRIVATE VisionEngine::bop)
ve_enable_warnings(run_vision_pipeline)

if(BUILD_TESTING)
  add_executable(vision_phase1_tests tests/pointcloud_test.cpp tests/bop_test.cpp)
  target_link_libraries(vision_phase1_tests PRIVATE VisionEngine::bop vision_png GTest::gtest_main)
  ve_enable_warnings(vision_phase1_tests)
  gtest_discover_tests(vision_phase1_tests DISCOVERY_TIMEOUT 30)
endif()
