find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)

add_library(gimbal_mpc_lib SHARED
    src/second_order_position_mpc.cpp
    src/GimbalMpcController.cpp
)

target_include_directories(gimbal_mpc_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(gimbal_mpc_lib PUBLIC
    tinympcstatic
    Eigen3::Eigen
    ${OpenCV_LIBS}
    google_logger_lib
)
