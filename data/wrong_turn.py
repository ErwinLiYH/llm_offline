"""Plan and verify one uniformly sampled wrong turn on a shortest reference route."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crossmaze.eval_position import _cell_neighbors, _shortest_path_tree


STRATEGY = "uniform_wrong_turn_v2"
CLASSIFIER_VERSION = 2
DEFAULT_BRANCH_CELLS = 10


def validate_branch_limit(value):
    if type(value) is not int or value < 1:
        raise ValueError("wrong_branch_cells must be a positive integer")
    return value


@dataclass(frozen=True)
class WrongTurn:
    reference: tuple
    fork_index: int
    branch: tuple

    @property
    def route(self):
        return self.reference[:self.fork_index + 1] + self.branch

    def record(self, first_wrong_step, limit):
        return {
            "reference": self.reference, "fork_index": self.fork_index, "branch": self.branch,
            "first_wrong_step": first_wrong_step,
            "stop_reason": "length" if len(self.branch) == limit else "dead_end",
        }


class WrongTurnMaze:
    def __init__(self, layout, scale):
        self.shape = (len(layout), len(layout[0]))
        self.scale = scale
        self.free = {(r, c) for r, row in enumerate(layout) for c, value in enumerate(row) if value != 1}
        self.neighbors = {c: _cell_neighbors(c, self.free) for c in self.free}
        self.distances = {}

    def reference_route(self, start, goal):
        if goal not in self.distances:
            _, self.distances[goal] = _shortest_path_tree(goal, self.free)
        distance = self.distances[goal]
        if start not in distance:
            raise ValueError("Wrong-turn start cannot reach its true goal")
        path = [start]
        while path[-1] != goal:
            current = path[-1]
            path.append(next(n for n in self.neighbors[current] if distance[n] == distance[current] - 1))
        return tuple(path)

    @staticmethod
    def goal_guard(goal):
        r, c = goal
        return {(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)}

    def _branch(self, first, blocked, limit, rng):
        # Only physical degree-one cells end a short branch. Running out of
        # unvisited legal neighbors in a loop or beside the reference does not.
        # A disconnected pocket or a very large limit can make a length stop
        # impossible. A spanning-tree walk finds any accessible true dead end
        # in linear time and often finds a full tail on its first pass.
        # A longer simple path in a cyclic pocket may use a non-tree edge.
        seen = {first}
        for tree_only in (True, False):
            stack = [(first,)]
            while stack:
                path = stack.pop()
                exits = self.neighbors[path[-1]]
                if len(path) == limit or len(exits) == 1:
                    return path
                visited = seen if tree_only else path
                choices = [n for n in exits if n not in blocked and n not in visited]
                rng.shuffle(choices)
                if tree_only:
                    seen.update(choices)
                stack.extend(path + (n,) for n in choices)
            if len(seen) < limit:
                return None
        return None

    def sample(self, start, goal, limit, rng):
        guard = self.goal_guard(goal)
        if start in guard:
            return None
        reference = self.reference_route(start, goal)
        blocked = guard.union(reference)
        distance = self.distances[goal]
        forks = []
        for index, cell in enumerate(reference):
            if cell in guard:
                break
            branches = []
            for exit_cell in self.neighbors[cell]:
                if exit_cell in blocked or distance[exit_cell] <= distance[cell]:
                    continue
                branch = self._branch(exit_cell, blocked, limit, rng)
                if branch is not None:
                    branches.append(branch)
            if branches:
                forks.append((index, branches))
        if not forks:
            return None
        index, branches = forks[rng.integers(len(forks))]
        return WrongTurn(reference, index, branches[rng.integers(len(branches))])

    def cells(self, xy):
        # Gymnasium Robotics uses the center of the rectangular maze as origin.
        # Keep wall/out-of-bounds cells visible when validating actual motion.
        xy = np.asarray(xy)
        rows, cols = self.shape
        return np.floor(np.stack((
            (rows * self.scale / 2 - xy[..., 1]) / self.scale,
            (xy[..., 0] + cols * self.scale / 2) / self.scale,
        ), axis=-1)).astype(np.int64)

    def verify(self, episode, record, limit, family):
        xy = episode.observations["achieved_goal"]
        goals = episode.observations["desired_goal"]
        start, goal = map(tuple, self.cells([xy[0], goals[0]]))
        if not (goals == goals[0]).all() or start not in self.free or goal not in self.free:
            raise ValueError("Wrong-turn episode has an invalid start or true goal")
        reference = self.reference_route(start, goal)
        if reference != tuple(map(tuple, record["reference"])):
            raise ValueError("Wrong-turn reference differs from the true shortest route")
        fork = record["fork_index"]
        branch = tuple(map(tuple, record["branch"]))
        if type(fork) is not int or not 0 <= fork < len(reference) or not 1 <= len(branch) <= limit:
            raise ValueError("Invalid wrong-turn fork or branch length")
        guard = self.goal_guard(goal)
        route = reference[:fork + 1] + branch
        if (guard.intersection(route) or set(reference).intersection(branch) or len(set(branch)) != len(branch)
                or any(b not in self.neighbors.get(a, ()) for a, b in zip(route, route[1:]))):
            raise ValueError("Wrong-turn route crosses a forbidden cell or edge")
        if self.distances[goal][branch[0]] <= self.distances[goal][reference[fork]]:
            raise ValueError("Wrong turn follows an equally valid shortest exit")
        reason = "length" if len(branch) == limit else "dead_end"
        if record["stop_reason"] != reason or (reason == "dead_end" and len(self.neighbors[branch[-1]]) != 1):
            raise ValueError("Wrong-turn stop is neither the cell limit nor a true dead end")

        positions = xy[1:, None, :]
        if family == "antmaze":
            positions = episode.infos["substep_xy"]
            if positions.shape != (len(xy) - 1, 5, 2) or not np.array_equal(positions[:, -1], xy[1:]):
                raise ValueError("AntMaze wrong turn requires all five physics frames per action")
        # Every change must be the next cardinal edge of the route. The straight
        # segment between successive frames then lies inside their two cells.
        frames = self.cells(positions).reshape(-1, 2)
        changes = np.flatnonzero(np.any(np.diff(frames, axis=0, prepend=[start]), axis=1))
        if not np.array_equal(frames[changes], route[1:]):
            raise ValueError("Actual motion deviates from the certified wrong-turn route")
        action = changes // positions.shape[1]
        if (type(record["first_wrong_step"]) is not int or record["first_wrong_step"] != action[fork]
                or action[-1] != len(episode.actions) - 1):
            raise ValueError("Wrong-turn entry or final action disagrees with actual motion")
