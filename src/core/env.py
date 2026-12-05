"""Environment for motion planning sampling"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from shapely.geometry import box, Polygon, Point, LineString

from src.core.state import State
from src.core.state_space import RealVectorStateSpace
from src.samplers.space_info import SpaceInformation


class Environment2D:
    def __init__(self, x_min, x_max, y_min, y_max):
        if x_min >= x_max or y_min >= y_max:
            raise ValueError("Invalid environment bounds.")

        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.boundary = box(self.x_min, self.y_min, self.x_max, self.y_max)
        self.obstacles: List[Polygon] = []

    def add_obstacle(self, vertices):
        obstacle = Polygon(vertices)
        if obstacle.is_empty or not obstacle.is_valid:
            raise ValueError("Obstacle must be a valid, non-empty polygon.")
        if not self.boundary.covers(obstacle):
            raise ValueError("Obstacle must lie inside the environment.")
        self.obstacles.append(obstacle)

    def is_state_valid(self, state: State):
        """Collision checker"""
        if not isinstance(state, State):
            raise TypeError("Expected a State instance.")
        if state.dimension != 2:
            raise ValueError("Environment2D requires 2D states.")

        point = Point(float(state[0]), float(state[1]))

        if not self.boundary.covers(point):
            return False

        return not any(obs.contains(point) for obs in self.obstacles)

    def is_edge_valid(self, state1, state2):
        """Check if the line between state1 and state2 is valid (collision free) or not"""
        if not isinstance(state1, State) or not isinstance(state2, State):
            raise TypeError("Expected State instances.")

        if state1.dimension != 2 or state2.dimension != 2:
            raise ValueError("Environment2D requires 2D states.")

        p1 = (float(state1[0]), float(state1[1]))
        p2 = (float(state2[0]), float(state2[1]))
        line = LineString([p1, p2])

        if not self.boundary.covers(line):
            return False

        return not any(line.intersects(obs) for obs in self.obstacles)

    def create_state_space(self):
        """Create a state space matching the environment bounds"""

        space = RealVectorStateSpace(2)
        space.set_bounds(
            [self.x_min, self.y_min],
            [self.x_max, self.y_max]
        )
        return space

    def create_space_information(self):
        """Create space information using collision checker"""

        space = self.create_state_space()
        return SpaceInformation(
            space=space,
            check_validity_fn=self.is_state_valid,
            check_motion_fn=self.is_edge_valid,
        )


class Environment3D:
    def __init__(self, x_min: float, x_max: float, y_min: float, y_max: float, z_min: float, z_max: float):
        if x_min >= x_max or y_min >= y_max or z_min >= z_max:
            raise ValueError("Invalid 3D environment bounds.")

        self.bounds_min = np.array([x_min, y_min, z_min], dtype=float)
        self.bounds_max = np.array([x_max, y_max, z_max], dtype=float)
        self.obs_mins: List[np.ndarray] = []
        self.obs_maxs: List[np.ndarray] = []

    def add_box_obstacle(self, min_corner: Tuple[float, float, float], max_corner: Tuple[float, float, float]):
        b_min = np.asarray(min_corner, dtype=float)
        b_max = np.asarray(max_corner, dtype=float)

        if b_min.shape != (3,) or b_max.shape != (3,):
            raise ValueError("Box corners must be 3D coordinates.")
        if np.any(b_min >= b_max):
            raise ValueError("Box min_corner must be strictly less than max_corner.")
        if np.any(b_min < self.bounds_min) or np.any(b_max > self.bounds_max):
            raise ValueError("Obstacle must lie inside the environment bounds.")

        self.obs_mins.append(b_min)
        self.obs_maxs.append(b_max)

    def is_state_valid(self, state: State) -> bool:
        if not isinstance(state, State):
            raise TypeError("Expected a State instance.")
        if state.dimension != 3:
            raise ValueError("Environment3D requires 3D states.")

        p = np.asarray(state.values, dtype=float)
        if np.any(p < self.bounds_min) or np.any(p > self.bounds_max):
            return False

        if not self.obs_mins:
            return True

        mins = np.asarray(self.obs_mins)
        maxs = np.asarray(self.obs_maxs)
        inside = np.all((p > mins) & (p < maxs), axis=1)
        return not bool(np.any(inside))

    def is_edge_valid(self, state1: State, state2: State) -> bool:
        if not isinstance(state1, State) or not isinstance(state2, State):
            raise TypeError("Expected State instances.")
        if state1.dimension != 3 or state2.dimension != 3:
            raise ValueError("Environment3D requires 3D states.")

        p1 = np.asarray(state1.values, dtype=float)
        p2 = np.asarray(state2.values, dtype=float)

        if np.any(p1 < self.bounds_min) or np.any(p1 > self.bounds_max):
            return False
        if np.any(p2 < self.bounds_min) or np.any(p2 > self.bounds_max):
            return False

        if not self.obs_mins:
            return True

        mins = np.asarray(self.obs_mins)
        maxs = np.asarray(self.obs_maxs)

        d = p2 - p1
        t_min = np.zeros(len(mins), dtype=float)
        t_max = np.ones(len(mins), dtype=float)

        for axis in range(3):
            if abs(d[axis]) < 1e-12:
                outside = (p1[axis] < mins[:, axis]) | (p1[axis] > maxs[:, axis])
                if np.all(outside):
                    return True
                t_min = np.where(outside, 2.0, t_min)
            else:
                inv_d = 1.0 / d[axis]
                t1 = (mins[:, axis] - p1[axis]) * inv_d
                t2 = (maxs[:, axis] - p1[axis]) * inv_d
                t_min = np.maximum(t_min, np.minimum(t1, t2))
                t_max = np.minimum(t_max, np.maximum(t1, t2))

        return not bool(np.any(t_min <= t_max))

    def create_state_space(self) -> RealVectorStateSpace:
        space = RealVectorStateSpace(3)
        space.set_bounds(self.bounds_min.tolist(), self.bounds_max.tolist())
        return space

    def create_space_information(self) -> SpaceInformation:
        space = self.create_state_space()
        return SpaceInformation(
            space=space,
            check_validity_fn=self.is_state_valid,
            check_motion_fn=self.is_edge_valid,
        )
