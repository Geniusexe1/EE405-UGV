# team5_nav_plugins

A C++ critic for the Nav2 MPPI controller: `mppi::critics::AxisAlignCritic`.

The JetRover's mecanum base drives at 0.54 m/s along any of its axes but only about 0.38 m/s diagonally. The critic
penalises the angle between the path direction and the nearest body axis (+x, −x, +y, −y), so the robot turns by at
most 45° and then drives or strafes along an axis. Side and back penalties make it prefer driving forward, where the
lidar can see.

It replaces the stock `PathAngleCritic` in `navigation/config/nav2_controller_mppi.yaml`.

## Build

```bash
colcon build --packages-select team5_nav_plugins
```

It is built with `XTENSOR_USE_XSIMD` to match the ROS 2 Humble MPPI binary. Open a new terminal after the first
build, otherwise Nav2 cannot find the plugin.
