cmake_minimum_required(VERSION 3.8)
project(team5_nav_plugins)

find_package(ament_cmake REQUIRED)
find_package(nav2_mppi_controller REQUIRED)
find_package(pluginlib REQUIRED)
find_package(angles REQUIRED)
find_package(rclcpp REQUIRED)
find_package(xtensor REQUIRED)
find_package(xsimd REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(team5_mppi_critics SHARED src/axis_align_critic.cpp)
target_compile_features(team5_mppi_critics PUBLIC cxx_std_17)
# The installed MPPI was built with xsimd (xtensor buffers use xsimd::aligned_allocator<float, 32>).
# These defines make our xtensor types identical to theirs; otherwise CriticData would not match.
target_compile_definitions(team5_mppi_critics PRIVATE XTENSOR_USE_XSIMD XTENSOR_DEFAULT_ALIGNMENT=32)
ament_target_dependencies(team5_mppi_critics nav2_mppi_controller pluginlib angles rclcpp)
target_link_libraries(team5_mppi_critics xtensor xsimd)

pluginlib_export_plugin_description_file(nav2_mppi_controller critics.xml)

install(TARGETS team5_mppi_critics
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(FILES critics.xml DESTINATION share/${PROJECT_NAME})

ament_package()
