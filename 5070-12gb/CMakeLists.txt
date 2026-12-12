# 5070-12gb only: the demo harness and the physics exercise. The root CMakeLists.txt includes this when the card is an RTX 5070.
tc_executable(proof demo demo/proof.cpp)
tc_executable(physics physics_exercise physics_exercise/physics.cpp)
target_link_libraries(physics PRIVATE user32 gdi32)
tc_python_step(demo_modules ${CMAKE_CURRENT_SOURCE_DIR}/demo/gen_peak.py)
tc_python_step(physics_modules ${CMAKE_CURRENT_SOURCE_DIR}/physics_exercise/gen_physics.py)
