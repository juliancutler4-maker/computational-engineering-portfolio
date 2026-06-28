# Project 04 — ROS2 A\* Path Planner

A production-ready ROS2 node implementing A\* and Dijkstra path planning on 2D occupancy grids, compatible with the ROS2 Navigation Stack (Nav2).

## Features

- **A\* with octile heuristic** for optimal paths with diagonal movement
- **Obstacle inflation** via binary dilation (configurable radius)
- ROS2 pub/sub architecture: subscribes to `/map`, publishes to `/planned_path`
- JSON planning statistics published on `/planning_stats`
- Algorithm selectable at runtime via ROS2 parameter

## Topics

| Topic | Type | Direction |
|-------|------|-----------|
| `/map` | `nav_msgs/OccupancyGrid` | Subscribe |
| `/goal_pose` | `geometry_msgs/PoseStamped` | Subscribe |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | Subscribe |
| `/planned_path` | `nav_msgs/Path` | Publish |
| `/planning_stats` | `std_msgs/String` (JSON) | Publish |

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `algorithm` | `"astar"` | `"astar"` or `"dijkstra"` |
| `inflation_radius` | `0.2` | Obstacle inflation radius [m] |

## Usage

```bash
# Build
cd ~/ros2_ws
colcon build --packages-select ros2_pkg
source install/setup.bash

# Run
ros2 run ros2_pkg path_planner_node --ros-args -p algorithm:=astar -p inflation_radius:=0.3

# Set a goal (in another terminal)
ros2 topic pub /goal_pose geometry_msgs/PoseStamped \
  '{header: {frame_id: map}, pose: {position: {x: 5.0, y: 3.0}, orientation: {w: 1.0}}}'
```

## Testing (no ROS2 required)

The planning algorithms are fully unit-testable without a ROS2 installation:

```bash
pytest ../../tests/test_path_planner.py -v
```

## Files

```
04_ros2_path_planner/
├── path_planner_node.py   # ROS2 node + A*/Dijkstra algorithms
└── README.md
```
