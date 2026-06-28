"""
Tests for the ROS2 Path Planner Algorithms (standalone, no ROS2 required)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'projects', '04_ros2_path_planner'))

import numpy as np
import pytest

from path_planner_node import astar, inflate_obstacles


class TestAstar:
    def test_simple_open_field(self):
        grid = np.zeros((10, 10), dtype=np.uint8)
        path = astar(grid, (0, 0), (9, 9))
        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (9, 9)

    def test_no_path_blocked(self):
        grid = np.zeros((5, 5), dtype=np.uint8)
        grid[:, 2] = 1   # full vertical wall
        path = astar(grid, (2, 0), (2, 4))
        assert path is None

    def test_path_avoids_obstacles(self):
        grid = np.zeros((7, 7), dtype=np.uint8)
        grid[3, 1:5] = 1   # horizontal wall
        path = astar(grid, (2, 2), (5, 2))
        assert path is not None
        for (r, c) in path:
            assert grid[r, c] == 0, f"Path passes through obstacle at ({r},{c})"

    def test_start_equals_goal(self):
        grid = np.zeros((5, 5), dtype=np.uint8)
        path = astar(grid, (2, 2), (2, 2))
        assert path is not None
        assert len(path) == 1

    def test_path_connectivity(self):
        """Each step in the path must move to an 8-connected neighbour."""
        grid = np.zeros((15, 15), dtype=np.uint8)
        path = astar(grid, (0, 0), (14, 14))
        assert path is not None
        for i in range(len(path) - 1):
            r1, c1 = path[i]
            r2, c2 = path[i+1]
            assert max(abs(r2-r1), abs(c2-c1)) == 1, "Non-adjacent step found in path"


class TestInflateObstacles:
    def test_inflation_grows_obstacles(self):
        grid = np.zeros((10, 10), dtype=np.uint8)
        grid[5, 5] = 1
        inflated = inflate_obstacles(grid, radius_cells=2)
        # Original cell must stay occupied
        assert inflated[5, 5] == 1
        # Cells within radius must be occupied
        assert inflated[5, 6] == 1
        assert inflated[6, 5] == 1

    def test_free_space_preserved_at_distance(self):
        grid = np.zeros((20, 20), dtype=np.uint8)
        grid[10, 10] = 1
        inflated = inflate_obstacles(grid, radius_cells=2)
        # Far corner should remain free
        assert inflated[0, 0] == 0
