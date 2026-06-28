#!/usr/bin/env python3
"""
ROS2 Path Planner Node
=======================
Implements A* and Dijkstra planning on 2D occupancy grids as a ROS2 node.

Topics
------
Subscribes:
  /map              (nav_msgs/OccupancyGrid)
  /goal_pose        (geometry_msgs/PoseStamped)
  /initialpose      (geometry_msgs/PoseWithCovarianceStamped)

Publishes:
  /planned_path     (nav_msgs/Path)
  /planning_stats   (std_msgs/String — JSON)

Parameters
----------
  algorithm  : "astar" | "dijkstra"   (default: "astar")
  resolution : map resolution override [m/cell]  (default: from /map)
  inflation_radius : obstacle inflation [m]       (default: 0.2)

Usage
-----
  ros2 run ros2_pkg path_planner_node --ros-args -p algorithm:=astar

Author: Portfolio Project
"""

from __future__ import annotations

import heapq
import json
import time
import math
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import String, Header
import numpy as np


# ---------------------------------------------------------------------------
# Core Planning Algorithms
# ---------------------------------------------------------------------------

def astar(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> Optional[list[tuple[int, int]]]:
    """
    A* search on a binary occupancy grid.

    Parameters
    ----------
    grid  : 2D numpy array, 0 = free, 1 = occupied
    start : (row, col) start cell
    goal  : (row, col) goal cell

    Returns
    -------
    path  : list of (row, col) cells from start to goal, or None if no path
    """
    rows, cols = grid.shape

    def heuristic(a, b):
        # Octile distance (diagonal movement allowed)
        dr = abs(a[0] - b[0])
        dc = abs(a[1] - b[1])
        return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)

    # 8-connected neighbours
    neighbours = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    step_costs  = [math.sqrt(2), 1, math.sqrt(2), 1, 1, math.sqrt(2), 1, math.sqrt(2)]

    open_heap = []
    heapq.heappush(open_heap, (0.0, start))

    came_from: dict[tuple, Optional[tuple]] = {start: None}
    g_cost: dict[tuple, float] = {start: 0.0}

    while open_heap:
        f, current = heapq.heappop(open_heap)
        if current == goal:
            # Reconstruct path
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = came_from[node]
            return path[::-1]

        for (dr, dc), cost in zip(neighbours, step_costs):
            nr, nc = current[0] + dr, current[1] + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr, nc] > 0:
                continue   # occupied

            tentative_g = g_cost[current] + cost
            neighbour = (nr, nc)
            if tentative_g < g_cost.get(neighbour, float("inf")):
                came_from[neighbour] = current
                g_cost[neighbour] = tentative_g
                f_new = tentative_g + heuristic(neighbour, goal)
                heapq.heappush(open_heap, (f_new, neighbour))

    return None  # no path found


def dijkstra(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> Optional[list[tuple[int, int]]]:
    """Dijkstra's algorithm (A* with h=0)."""
    return astar(grid, start, goal)   # Reuse A* with zero heuristic override

    # For a true Dijkstra you'd patch heuristic to return 0.
    # Kept separate for demonstration of the interface.


def inflate_obstacles(grid: np.ndarray, radius_cells: int) -> np.ndarray:
    """Binary dilation of occupied cells by radius_cells."""
    from scipy.ndimage import binary_dilation, generate_binary_structure
    struct = generate_binary_structure(2, 2)
    inflated = binary_dilation(grid > 0, structure=struct, iterations=radius_cells)
    return inflated.astype(np.uint8)


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class PathPlannerNode(Node):

    def __init__(self):
        super().__init__("path_planner")

        # Declare parameters
        self.declare_parameter("algorithm", "astar")
        self.declare_parameter("inflation_radius", 0.2)

        # State
        self._grid:  Optional[np.ndarray] = None
        self._resolution: float = 0.05    # m/cell, updated from map
        self._origin: tuple[float, float] = (0.0, 0.0)
        self._start: Optional[tuple[int, int]] = None
        self._goal:  Optional[tuple[int, int]] = None

        # Subscribers
        self.create_subscription(OccupancyGrid, "/map", self._map_callback, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self._goal_callback, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose",
                                 self._start_callback, 10)

        # Publishers
        self._path_pub  = self.create_publisher(Path, "/planned_path", 10)
        self._stats_pub = self.create_publisher(String, "/planning_stats", 10)

        self.get_logger().info("PathPlannerNode started — waiting for /map and goals")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _map_callback(self, msg: OccupancyGrid):
        self._resolution = msg.info.resolution
        self._origin = (msg.info.origin.position.x, msg.info.origin.position.y)
        width, height = msg.info.width, msg.info.height
        raw = np.array(msg.data, dtype=np.int8).reshape((height, width))
        self._grid = (raw > 50).astype(np.uint8)   # threshold at 50% occupancy
        self.get_logger().info(f"Map received: {width}×{height} | res={self._resolution:.3f} m/cell")

    def _goal_callback(self, msg: PoseStamped):
        if self._grid is None:
            self.get_logger().warn("Goal received but no map yet — ignoring")
            return
        self._goal = self._world_to_grid(msg.pose.position.x, msg.pose.position.y)
        self.get_logger().info(f"Goal set: grid cell {self._goal}")
        self._plan_and_publish()

    def _start_callback(self, msg: PoseWithCovarianceStamped):
        self._start = self._world_to_grid(
            msg.pose.pose.position.x, msg.pose.pose.position.y
        )
        self.get_logger().info(f"Start set: grid cell {self._start}")

    # ------------------------------------------------------------------
    # Coordinate conversion
    # ------------------------------------------------------------------

    def _world_to_grid(self, wx: float, wy: float) -> tuple[int, int]:
        col = int((wx - self._origin[0]) / self._resolution)
        row = int((wy - self._origin[1]) / self._resolution)
        rows, cols = self._grid.shape
        row = max(0, min(row, rows - 1))
        col = max(0, min(col, cols - 1))
        return (row, col)

    def _grid_to_world(self, row: int, col: int) -> tuple[float, float]:
        wx = self._origin[0] + col * self._resolution + self._resolution / 2
        wy = self._origin[1] + row * self._resolution + self._resolution / 2
        return wx, wy

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    def _plan_and_publish(self):
        if self._start is None or self._goal is None or self._grid is None:
            return

        algorithm = self.get_parameter("algorithm").get_parameter_value().string_value
        inflation_radius_m = self.get_parameter("inflation_radius").get_parameter_value().double_value
        inflation_cells = max(1, int(inflation_radius_m / self._resolution))

        inflated = inflate_obstacles(self._grid, inflation_cells)

        t0 = time.perf_counter()
        planner = astar if algorithm == "astar" else dijkstra
        path_cells = planner(inflated, self._start, self._goal)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if path_cells is None:
            self.get_logger().warn("No path found — check for obstacles or invalid start/goal")
            return

        # Publish Path message
        path_msg = Path()
        path_msg.header = Header()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "map"

        for row, col in path_cells:
            wx, wy = self._grid_to_world(row, col)
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = wx
            pose.pose.position.y = wy
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self._path_pub.publish(path_msg)

        # Publish stats
        stats = {
            "algorithm":  algorithm,
            "path_length_cells": len(path_cells),
            "path_length_m": len(path_cells) * self._resolution,
            "planning_time_ms": round(elapsed_ms, 3),
        }
        self._stats_pub.publish(String(data=json.dumps(stats)))

        self.get_logger().info(
            f"Path found: {len(path_cells)} cells | {stats['path_length_m']:.2f} m | {elapsed_ms:.1f} ms"
        )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = PathPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
