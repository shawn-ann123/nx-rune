add_executable(gimbal_motor_id
    gimbal_motor_id.cpp
)

target_link_libraries(gimbal_motor_id PRIVATE
    hardware_io_lib
)
