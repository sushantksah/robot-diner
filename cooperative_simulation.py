"""Partially observed robots, map sharing and coordinated movement.

The traffic controller reserves a route for one leader until it arrives or
new knowledge invalidates that route. Other robots may move concurrently off
the reserved route. Leader planning treats peers' current positions as walls;
peers cannot subsequently enter the reserved corridor. This conservative
policy breaks the mutual waiting caused by independently chosen routes.

Positions are always communicated for traffic safety. ``share_maps=False``
disables only environment-map sharing, for communication experiments.
The common goal is a rendezvous area: arrived robots leave the traffic grid,
as in BasicSimulation, so multiple robots can finish at the same coordinate.
"""

import argparse
import time
from typing import Iterable
from environment import Environment, Position, load_environment
from robot import Robot
from simulation import ALGORITHMS, HEURISTICS


class CooperativeSimulation:
    STALL_LIMIT = 12

    def __init__(self, env: Environment, algorithm: str = "A*",
                 heuristic: str = "Manhattan", weight: float = 1.5,
                 sensor_radius: int = 2, share_maps: bool = True,
                 defer_planning: bool = False):
        if env.num_robots < 1:
            raise ValueError("simulation needs at least one robot")
        if algorithm not in ALGORITHMS or heuristic not in HEURISTICS:
            raise ValueError("unknown algorithm or heuristic")
        if algorithm == "Weighted A*" and not 1 <= weight <= 2:
            raise ValueError("Weighted A* weight must be between 1 and 2")
        if not isinstance(sensor_radius, int) or sensor_radius < 1:
            raise ValueError("sensor_radius must be an integer of at least 1")
        self.env = env
        self.algorithm = algorithm
        self.heuristic = heuristic
        self.weight = weight
        self.sensor_radius = sensor_radius
        self.share_maps = share_maps
        self.defer_planning = defer_planning
        self.reset()

    def reset(self) -> None:
        self.tick = 0
        self.idle_ticks = 0
        self.total_moves = 0
        self.wait_ticks = 0
        self.plan_ms = 0.0
        self.planning_calls = 0
        self.replans = 0
        self.messages = 0
        self.cells_shared = 0
        self.leader_id = None
        self._priority_cursor = 0
        self.robots = [Robot(i + 1, pos, self.env.rows, self.env.cols,
                             self.sensor_radius)
                       for i, pos in enumerate(self.env.robot_starts)]
        for robot in self.robots:
            robot.arrived = robot.pos == self.env.rendezvous
        self._sense_and_share()
        # The visualizer can rebuild settings without running searches on
        # every selector click. step() refreshes paths before any movement.
        if not self.defer_planning:
            self._refresh_paths()

    def _sense_and_share(self) -> int:
        changed = sum(robot.sense(self.env, self.tick) for robot in self.robots)
        if not self.share_maps:
            return changed

        # Snapshot before delivery: received updates cannot turn into another
        # broadcast in this round. The shared-memory bus suppresses values a
        # recipient already knows and sends only newer, changed observations.
        snapshots = [(robot, dict(robot.observations)) for robot in self.robots]
        for sender, observations in snapshots:
            for recipient in self.robots:
                if recipient is sender:
                    continue
                payload = {
                    pos: observation for pos, observation in observations.items()
                    if (pos not in recipient.observations
                        or (observation[1] > recipient.observations[pos][1]
                            and observation[0] != recipient.observations[pos][0]))
                }
                if payload:
                    self.messages += 1
                    self.cells_shared += len(payload)
                    changed += recipient.receive(payload)
        return changed

    def _plan(self, robot: Robot, blocked: Iterable[Position] = ()) -> bool:
        start = time.perf_counter()
        self.replans += robot.planning_calls > 0
        self.planning_calls += 1
        try:
            return robot.plan(self.env.rendezvous, self.algorithm,
                              self.heuristic, self.weight, blocked)
        finally:
            self.plan_ms += (time.perf_counter() - start) * 1000

    def _refresh_paths(self) -> None:
        for robot in self.robots:
            if robot.arrived:
                continue
            if not robot.path_is_valid() or len(robot.path) < 2:
                if self.leader_id == robot.id:
                    self.leader_id = None
                self._plan(robot)

    def _priority_order(self):
        robots = self.robots[self._priority_cursor:] + self.robots[:self._priority_cursor]
        return [robot for robot in robots if not robot.arrived]

    def _choose_leader(self):
        active = [robot for robot in self.robots if not robot.arrived]
        for robot in active:
            if robot.id == self.leader_id:
                peers = {other.pos for other in active if other is not robot}
                if (robot.path_is_valid() and len(robot.path) >= 2
                        and not peers.intersection(robot.path[1:])):
                    return robot
                self.leader_id = None

        for robot in self._priority_order():
            peers = {other.pos for other in active if other is not robot}
            if self._plan(robot, peers):
                self.leader_id = robot.id
                self._priority_cursor = robot.id % len(self.robots)
                return robot
        return None

    def step(self) -> None:
        if self.done or self.stalled:
            return
        self.tick += 1
        changed = self._sense_and_share()
        self._refresh_paths()
        leader = self._choose_leader()
        goal = self.env.rendezvous
        active = [robot for robot in self.robots if not robot.arrived]
        occupied = {robot.pos for robot in active}
        reserved = set(leader.path) - {goal} if leader is not None else set()
        claimed = set()
        moves = []

        order = ([leader] if leader is not None else [])
        order += [robot for robot in self._priority_order() if robot is not leader]
        for robot in order:
            forbidden = (occupied - {robot.pos}) | claimed
            if robot is not leader:
                forbidden |= reserved
            forbidden.discard(goal)
            if len(robot.path) >= 2 and robot.path[1] in forbidden:
                self._plan(robot, forbidden)

            if len(robot.path) >= 2:
                target = robot.path[1]
                # The sensor has already observed every adjacent cell. No
                # ground-truth lookup is used by planning or traffic control.
                if target not in forbidden and robot.local_map[target[0]][target[1]] == 0:
                    moves.append((robot, target))
                    if target != goal:
                        claimed.add(target)
                    continue
            robot.blocked_ticks += 1
            self.wait_ticks += 1

        # Apply proposals together. Forbidding all initially occupied cells
        # prevents vertex collisions, head-on edge swaps and following into a
        # cell during the same tick that its previous occupant leaves it.
        for robot, target in moves:
            robot.path.pop(0)
            robot.pos = target
            robot.trail.append(target)
            robot.blocked_ticks = 0
            robot.arrived = target == goal
            self.total_moves += 1
            if robot.arrived and robot.id == self.leader_id:
                self.leader_id = None

        # Discover and share from the new positions immediately, so the
        # displayed paths never continue through a newly observed obstacle.
        changed += self._sense_and_share()
        self._refresh_paths()
        self.idle_ticks = 0 if moves or changed else self.idle_ticks + 1

    def set_obstacle(self, pos: Position, blocked: bool = True) -> None:
        """Change the true world between ticks, without revealing it to robots.

        This optional hook supports obstacle-insertion/removal experiments.
        Robots learn the change only when it is sensed or shared. Changes
        resume an idle simulation; reset keeps the world's current obstacles.
        """
        if not self.env.in_bounds(pos):
            raise ValueError("obstacle position is outside the map")
        if (pos == self.env.rendezvous or pos in self.env.robot_starts
                or any(robot.pos == pos for robot in self.robots)):
            raise ValueError("cannot change the rendezvous, a start, or an occupied cell")
        self.env.grid[pos[0]][pos[1]] = int(blocked)
        self.idle_ticks = 0

    @property
    def done(self) -> bool:
        return all(robot.arrived for robot in self.robots)

    @property
    def stalled(self) -> bool:
        return not self.done and self.idle_ticks >= self.STALL_LIMIT

    @property
    def known_cells(self):
        """Team-wide display overlay; planners still use private robot maps."""
        return set().union(*(robot.observations.keys() for robot in self.robots))

    @property
    def discovered(self):
        latest = {}
        for robot in self.robots:
            for pos, observation in robot.observations.items():
                if pos not in latest or observation[1] > latest[pos][1]:
                    latest[pos] = observation
        return {pos for pos, (value, _) in latest.items() if value == 1}

    @property
    def metrics(self):
        """Numeric measurements for Member 4; paths count moves, not vertices."""
        return {
            "ticks": self.tick,
            "arrived": sum(robot.arrived for robot in self.robots),
            "total_moves": self.total_moves,
            "wait_ticks": self.wait_ticks,
            "planning_calls": self.planning_calls,
            "replans": self.replans,
            "planning_ms": self.plan_ms,
            "messages": self.messages,
            "cells_shared": self.cells_shared,
            "known_cells": len(self.known_cells),
            "path_costs": {robot.id: len(robot.trail) - 1 for robot in self.robots},
        }

    @property
    def stats(self):
        return {
            "Tick": self.tick,
            "Arrived": f"{sum(robot.arrived for robot in self.robots)}/{len(self.robots)}",
            "Total moves": self.total_moves,
            "Replans": self.replans,
            "Planning time": f"{self.plan_ms:.2f} ms",
            "Messages": self.messages,
            "Cells shared": self.cells_shared,
            "Known cells": f"{len(self.known_cells)}/{self.env.rows * self.env.cols}",
        }


def main():
    parser = argparse.ArgumentParser(description="Run Member 3's simulation without Pygame")
    parser.add_argument("--map", default="maps/restaurant.txt")
    parser.add_argument("--robots", type=int)
    parser.add_argument("--algo", default="A*", choices=list(ALGORITHMS))
    parser.add_argument("--heuristic", default="Manhattan", choices=list(HEURISTICS))
    parser.add_argument("--weight", type=float, default=1.5)
    parser.add_argument("--sensor-radius", type=int, default=2)
    parser.add_argument("--no-sharing", action="store_true")
    parser.add_argument("--max-ticks", type=int, default=10000)
    args = parser.parse_args()
    if args.max_ticks < 1:
        parser.error("--max-ticks must be at least 1")
    env = load_environment(args.map)
    if args.robots is not None:
        env = env.with_robots(args.robots)
    sim = CooperativeSimulation(env, args.algo, args.heuristic, args.weight,
                                args.sensor_radius, not args.no_sharing)
    for _ in range(args.max_ticks):
        sim.step()
        if sim.done or sim.stalled:
            break
    print("All robots arrived" if sim.done else "Stalled" if sim.stalled else "Tick limit reached")
    for key, value in sim.metrics.items():
        print(f"{key}: {value}")
    return 0 if sim.done else 1


if __name__ == "__main__":
    raise SystemExit(main())
