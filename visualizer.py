"""
visualizer.py  --  Pygame view of the Robot Diner (Member 1).

INTUITION
---------
Think of this file as a TV for the simulation. It does no planning itself:
every frame it asks the simulation "where is everyone, and what are their
paths?" and paints that. The simulation advances one "tick" at a time, and the
TV decides how often to call tick (the speed control).

Run it:
    pip install pygame
    python visualizer.py                                   # default restaurant map
    python visualizer.py --map maps/example.txt --robots 2
    python visualizer.py --map maps/restaurant_large.txt --algo "Weighted A*" --weight 1.5
    python visualizer.py --sensor-radius 1 --no-sharing
    python visualizer.py --basic                            # full-knowledge baseline

Controls (mouse buttons in the right panel, or keys):
    SPACE        play / pause            S or RIGHT   one step
    R            reset                   UP / DOWN    faster / slower
    A            next algorithm          H            next heuristic
    F            restaurant / team-knowledge view
    1 2 3 4      number of robots        + / -        Weighted A* weight
    Q or ESC     quit

Headless screenshot (for the report / testing, needs no display):
    python visualizer.py --screenshot out.png --ticks 15
"""

import argparse
import math
import os
import sys
import pygame

# .env files are optional; local search algorithms need no API credentials.
try:
    from dotenv import load_dotenv
except ModuleNotFoundError as exc:
    if exc.name != "dotenv":
        raise
else:
    load_dotenv()

from collections import deque
from functools import partial
from environment import Environment, load_environment
from simulation import ALGORITHMS, HEURISTICS, BasicSimulation
from cooperative_simulation import CooperativeSimulation
from restaurant import make_restaurant



# The headless flag must be applied BEFORE pygame is imported/initialised.
if "--screenshot" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# --------------------------------------------------------------------------
# Look and feel (Okabe-Ito colour-blind-friendly palette for the robots)
# --------------------------------------------------------------------------
FLOOR_A = (244, 233, 212)
FLOOR_B = (237, 224, 202)
WALL = (67, 58, 53)
TABLE = (126, 79, 48)
TABLE_TOP = (199, 148, 96)
SEAT = (48, 105, 99)
SCENE_BG = (250, 246, 236)
SCENE_TEXT = (67, 58, 53)
SCENE_DIM = (128, 119, 101)
RENDEZVOUS = (0, 158, 115)
PANEL_BG = (30, 32, 40)
PANEL_TEXT = (230, 232, 238)
PANEL_DIM = (150, 155, 168)
BUTTON = (58, 62, 78)
BUTTON_HOVER = (80, 86, 108)
ROBOT_COLORS = [(213, 94, 0), (0, 114, 178), (204, 121, 167), (230, 159, 0)]

PANEL_W = 280
MAX_GRID_W, MAX_GRID_H = 900, 600
SPEEDS = [1, 2, 4, 8, 15, 30]  # ticks per second


class Button:
    """A clickable rectangle. `label` is a function so the text can change (Play/Pause)."""

    def __init__(self, rect, label, action):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action


class App:
    def __init__(self, env: Environment, algorithm="A*", heuristic="Manhattan",
                 weight=1.5, robots=None, sim_factory=None,
                 robot_view=False):
        self.base_env = env                       # the full map (all robots)
        self.algorithm = algorithm
        self.heuristic = heuristic
        self.weight = weight
        self.n_robots = robots or env.num_robots
        self.sim_factory = sim_factory or partial(CooperativeSimulation, defer_planning=True)
        self.speed_idx = 2
        self.playing = False
        self.notice = ""
        self.accum = 0.0                          # time since last tick
        self.robot_view = robot_view             # display only; never changes robot knowledge

        # Pixel sizes depend on the map so big maps still fit on screen.
        self.cell = max(10, min(40, MAX_GRID_W // env.cols, MAX_GRID_H // env.rows))
        self.map_x, self.map_y = 18, 76
        self.map_w, self.map_h = env.cols * self.cell, env.rows * self.cell
        self.grid_w = self.map_w + 36             # left scene width; panel starts here
        self.grid_h = self.map_y + self.map_h
        self.win_w = self.grid_w + PANEL_W
        self.win_h = max(self.grid_h + 116, 760)

        pygame.init()
        pygame.display.set_caption(f"The Robot Diner - {env.name or 'map'}")
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        self.font_big = pygame.font.Font(None, 32)
        self.font = pygame.font.Font(None, 23)
        self.font_small = pygame.font.Font(None, 18)
        self.font_cell = pygame.font.Font(None, max(14, int(self.cell * 0.7)))
        self.font_brand = pygame.font.SysFont("Georgia", 27, bold=True)
        self.font_label = pygame.font.Font(None, max(13, min(19, self.cell)))

        self._wall_cells = self._find_walls()
        self._diner = self._restaurant_layout()
        self._tables = self._find_tables()
        self.buttons = self._build_buttons()
        self.rebuild()

    # ---- simulation management ---------------------------------------------
    def rebuild(self):
        """(Re)create the simulation from the current settings, paused at tick 0."""
        env = self.base_env.with_robots(self.n_robots)
        sim = self.sim_factory(env, self.algorithm, self.heuristic, self.weight)
        self.env = env
        self.sim = sim
        self.playing = False
        self.accum = 0.0
        self.notice = "Press Play or Step to plan"

    def _find_walls(self):
        """
        Group touching obstacle cells into blobs. A blob that touches the outer
        border, or is bigger than a 2x2 table (4 cells), is drawn as WALL
        (dark: building walls, kitchen counters); small free-standing blobs are
        drawn as TABLES (wood). Purely cosmetic -- the map file only has 0/1.
        """
        env = self.base_env
        walls, seen = set(), set()
        for r0 in range(env.rows):
            for c0 in range(env.cols):
                if env.grid[r0][c0] != 1 or (r0, c0) in seen:
                    continue
                blob, queue = [], deque([(r0, c0)])   # flood-fill one blob
                seen.add((r0, c0))
                while queue:
                    r, c = queue.popleft()
                    blob.append((r, c))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        n = (r + dr, c + dc)
                        if (0 <= n[0] < env.rows and 0 <= n[1] < env.cols
                                and env.grid[n[0]][n[1]] == 1 and n not in seen):
                            seen.add(n)
                            queue.append(n)
                touches_border = any(r in (0, env.rows - 1) or c in (0, env.cols - 1)
                                     for r, c in blob)
                if touches_border or len(blob) > 4:
                    walls.update(blob)
        return walls

    def _find_tables(self):
        """Combine 2x2 obstacle blocks into furniture; keep its true footprint."""
        if self._diner:
            # Generated tables next to the perimeter touch wall components,
            # but are still furniture. Recognize the generator's placements.
            kh, kw, mid = self._diner
            return [(r, c) for r in range(1, self.base_env.rows - 2, 3)
                    for c in range(1, self.base_env.cols - 2, 3)
                    if r + 1 <= self.base_env.rows - 2 and c + 1 <= self.base_env.cols - 2
                    and (r + 1 < mid - 1 or r > mid + 1)
                    and not (r <= kh + 2 and c <= kw + 2)
                    and ((r // 3) + (c // 3)) % 4 != 3
                    and all(self.base_env.grid[r + dr][c + dc] == 1
                            for dr in (0, 1) for dc in (0, 1))]
        tables, used = [], set()
        for r in range(self.base_env.rows - 1):
            for c in range(self.base_env.cols - 1):
                cells = {(r + dr, c + dc) for dr in (0, 1) for dc in (0, 1)}
                if (not cells.intersection(used | self._wall_cells)
                        and all(self.base_env.grid[a][b] == 1 for a, b in cells)):
                    tables.append((r, c))
                    used.update(cells)
        return tables

    def _restaurant_layout(self):
        """Recognize generated diner maps without inventing zones on other maps.

        These decorations are viewer metadata, never input to the planners.
        """
        env = self.base_env
        if env.rows < 13 or env.cols < 20 or not 1 <= env.num_robots <= 4:
            return None
        reference = make_restaurant(env.rows, env.cols, env.num_robots)
        if env.grid != reference.grid or env.robot_starts != reference.robot_starts:
            return None
        return max(3, env.rows // 4), max(6, env.cols // 3), env.rows // 2

    # ---- controls -------------------------------------------------------------
    def _cycle(self, names, current, step):
        keys = list(names)
        return keys[(keys.index(current) + step) % len(keys)]

    def toggle_play(self):
        if not (self.sim.done or self.sim.stalled):
            self.playing = not self.playing

    def step_once(self):
        self.playing = False
        self._step_simulation()

    def _step_simulation(self):
        try:
            self.sim.step()
        except (ImportError, ValueError) as exc:
            if self.algorithm != "Generative AI":
                raise
            self.playing = False
            self.notice = "GenAI unavailable; see terminal"
            print(f"Generative AI unavailable: {exc}. Select another algorithm.")
            return False
        self.notice = ""
        return True

    def change_algorithm(self, step):
        previous = self.algorithm
        self.algorithm = self._cycle(ALGORITHMS, self.algorithm, step)
        try:
            self.rebuild()
        except (ImportError, ValueError) as exc:
            attempted = self.algorithm
            self.algorithm = previous
            if attempted != "Generative AI":
                raise
            self.playing = False
            self.notice = "GenAI unavailable; see terminal"
            print(f"Generative AI unavailable: {exc}. Keeping {previous}.")

    def change_heuristic(self, step):
        self.heuristic = self._cycle(HEURISTICS, self.heuristic, step)
        self.rebuild()

    def change_robots(self, step):
        self.n_robots = max(1, min(self.base_env.num_robots, self.n_robots + step))
        self.rebuild()

    def change_weight(self, step):
        self.weight = round(max(1.0, min(2.0, self.weight + step * 0.25)), 2)
        if self.algorithm == "Weighted A*":
            self.rebuild()

    def change_speed(self, step):
        self.speed_idx = max(0, min(len(SPEEDS) - 1, self.speed_idx + step))

    def toggle_view(self):
        self.robot_view = not self.robot_view

    def _build_buttons(self):
        x0 = self.grid_w + 16
        w = PANEL_W - 32
        b = []

        def row_of_three(y, items):
            bw = (w - 16) // 3
            for i, (label, action) in enumerate(items):
                b.append(Button((x0 + i * (bw + 8), y, bw, 34), label, action))

        def selector(y, label_fn, minus, plus):
            b.append(Button((x0, y, 34, 30), lambda: "<", minus))
            b.append(Button((x0 + w - 34, y, 34, 30), lambda: ">", plus))
            b.append(Button((x0 + 40, y, w - 80, 30), label_fn, lambda: None))

        row_of_three(78, [
            (lambda: "Pause" if self.playing else "Play", self.toggle_play),
            (lambda: "Step", self.step_once),
            (lambda: "Reset", self.rebuild),
        ])
        selector(150, lambda: f"Speed {SPEEDS[self.speed_idx]}/s",
                 lambda: self.change_speed(-1), lambda: self.change_speed(1))
        selector(212, lambda: self.algorithm,
                 lambda: self.change_algorithm(-1), lambda: self.change_algorithm(1))
        selector(274, lambda: self.heuristic,
                 lambda: self.change_heuristic(-1), lambda: self.change_heuristic(1))
        selector(336, lambda: f"w = {self.weight:.2f}",
                 lambda: self.change_weight(-1), lambda: self.change_weight(1))
        selector(398, lambda: f"{self.n_robots} robot(s)",
                 lambda: self.change_robots(-1), lambda: self.change_robots(1))
        b.append(Button((self.map_x, self.grid_h + 18, 212, 30),
                        lambda: "View: team knowledge" if self.robot_view else "View: full restaurant",
                        self.toggle_view))
        return b

    # ---- drawing ------------------------------------------------------------------
    def center(self, pos):
        """Pixel centre of cell (row, col)."""
        return (self.map_x + pos[1] * self.cell + self.cell // 2,
                self.map_y + pos[0] * self.cell + self.cell // 2)

    def cell_rect(self, row, col):
        return pygame.Rect(self.map_x + col * self.cell,
                           self.map_y + row * self.cell, self.cell, self.cell)

    def draw_scene(self):
        pygame.draw.rect(self.screen, SCENE_BG, (0, 0, self.grid_w, self.win_h))
        title = self.font_brand.render("The Robot Diner", True, SCENE_TEXT)
        self.screen.blit(title, (self.map_x, 12))
        subtitle = "Autonomous service  /  Kitchen to rendezvous" if self._diner else "Multi-robot navigation"
        self.screen.blit(self.font_small.render(subtitle, True, SCENE_DIM), (self.map_x, 48))
        if self.grid_w > 640:
            label = "TEAM KNOWLEDGE" if self.robot_view else "RESTAURANT OVERVIEW"
            badge = self.font_small.render(label, True, SEAT)
            self.screen.blit(badge, (self.grid_w - badge.get_width() - 20, 28))
        frame = pygame.Rect(self.map_x - 5, self.map_y - 5, self.map_w + 10, self.map_h + 10)
        pygame.draw.rect(self.screen, (210, 199, 179), frame, border_radius=5)

        y = self.grid_h + 65
        legend = [(SEAT, "Kitchen"), (TABLE_TOP, "Dining tables"),
                  ((159, 186, 176), "Service aisle"), (RENDEZVOUS, "Rendezvous")]
        if not self._diner:
            legend = [(WALL, "Obstacles"), (RENDEZVOUS, "Rendezvous")]
        x = self.map_x
        for color, label in legend:
            if x + 125 > self.grid_w:
                break
            pygame.draw.rect(self.screen, color, (x, y + 2, 10, 10), border_radius=2)
            rendered = self.font_small.render(label, True, SCENE_TEXT)
            self.screen.blit(rendered, (x + 16, y))
            x += rendered.get_width() + 36
        note = ("F: switch view. Hidden tiles are unexplored; robot maps stay local."
                if self.robot_view else
                "F: switch view. Dim tiles are unexplored; robot maps stay local.")
        if self.grid_w < 640:
            note = "F: switch view. Robot maps stay local."
        self.screen.blit(self.font_small.render(note, True, SCENE_DIM), (self.map_x, y + 24))

    def _draw_table(self, row, col):
        cs = self.cell
        area = self.cell_rect(row, col)
        area.size = (2 * cs, 2 * cs)
        chair_w, chair_h = max(5, cs // 2), max(3, cs // 4)
        for x in (area.left + cs // 3, area.right - cs // 3 - chair_w):
            for y in (area.top + 1, area.bottom - chair_h - 1):
                pygame.draw.rect(self.screen, SEAT, (x, y, chair_w, chair_h), border_radius=2)
        tabletop = area.inflate(-max(7, cs // 3), -max(10, cs // 2))
        pygame.draw.ellipse(self.screen, TABLE, tabletop.move(0, 2))
        pygame.draw.ellipse(self.screen, TABLE_TOP, tabletop)
        pygame.draw.ellipse(self.screen, (222, 180, 128), tabletop, 1)
        plate_r = max(2, cs // 7)
        for x in (tabletop.centerx - cs // 3, tabletop.centerx + cs // 3):
            pygame.draw.circle(self.screen, (251, 245, 227), (x, tabletop.centery), plate_r + 1)
            pygame.draw.circle(self.screen, (218, 209, 187), (x, tabletop.centery), plate_r, 1)
        pygame.draw.circle(self.screen, SEAT, tabletop.center, max(2, cs // 9))

    def _draw_kitchen(self):
        if self._diner is None:
            return
        kh, kw, mid = self._diner
        cs = self.cell
        # Steel prep counters and burners occupy actual kitchen obstacles.
        for r in range(1, kh + 1):
            for c in range(1, kw + 1):
                if self.env.grid[r][c] != 1:
                    continue
                rect = self.cell_rect(r, c).inflate(-2, -2)
                pygame.draw.rect(self.screen, (131, 153, 148), rect, border_radius=2)
                pygame.draw.rect(self.screen, (207, 220, 211), rect.inflate(-3, -4), border_radius=2)
                if r == 1:
                    pygame.draw.circle(self.screen, (65, 83, 80), rect.center, max(3, cs // 4), 2)
                    pygame.draw.circle(self.screen, (112, 130, 123), rect.center, max(1, cs // 9))
                else:
                    board = rect.inflate(-max(5, cs // 3), -max(5, cs // 3))
                    pygame.draw.rect(self.screen, (209, 180, 128), board, border_radius=2)
                    pygame.draw.line(self.screen, SEAT, board.topleft, board.bottomright, 2)

        # Small signs on the existing perimeter wall identify the rooms.
        for label, col in (("KITCHEN", (kw + 1) // 2),
                           ("DINING ROOM", (kw + self.env.cols) // 2)):
            text = self.font_label.render(label, True, (248, 233, 204))
            self.screen.blit(text, text.get_rect(center=self.center((0, col))))
        # A preferred service aisle is a visual cue, not a movement restriction.
        for c in range(2, self.env.cols - 3, 3):
            if self.env.grid[mid][c] == 0:
                x, y = self.center((mid, c))
                pygame.draw.line(self.screen, (142, 172, 161), (x - cs // 4, y), (x + cs // 4, y), 2)
                pygame.draw.lines(self.screen, (142, 172, 161), False,
                                  [(x, y - 3), (x + cs // 4, y), (x, y + 3)], 2)

    def draw_map(self):
        cs, env = self.cell, self.env
        for r in range(env.rows):
            for c in range(env.cols):
                rect = self.cell_rect(r, c)
                if env.grid[r][c] == 0:
                    color = FLOOR_A if (r + c) % 2 == 0 else FLOOR_B
                    if self._diner:
                        kh, kw, mid = self._diner
                        if 1 <= r <= kh and 1 <= c <= kw:
                            color = (218, 233, 222) if (r + c) % 2 else (235, 243, 231)
                        elif mid - 1 <= r <= mid + 1:
                            color = (210, 226, 210) if (r + c) % 2 else (220, 234, 219)
                    pygame.draw.rect(self.screen, color, rect)
                    pygame.draw.rect(self.screen, (225, 218, 199), rect, 1)
                elif (r, c) in self._wall_cells:
                    pygame.draw.rect(self.screen, WALL, rect)
                    pygame.draw.line(self.screen, (95, 82, 70), rect.topleft, rect.topright, 1)
                else:
                    pygame.draw.rect(self.screen, FLOOR_A, rect)
                    # Unclassified isolated obstacles remain clearly solid.
                    pygame.draw.rect(self.screen, TABLE, rect.inflate(-2, -2), border_radius=3)

        for r, c in self._tables:
            if not all(env.grid[r + dr][c + dc] == 1 for dr in (0, 1) for dc in (0, 1)):
                continue
            # Remove per-cell blocks before drawing one coherent furniture item.
            area = self.cell_rect(r, c)
            area.size = (2 * cs, 2 * cs)
            pygame.draw.rect(self.screen, FLOOR_A, area)
            self._draw_table(r, c)
        self._draw_kitchen()

        # Rendezvous point: green tile with an R
        rrect = self.cell_rect(*env.rendezvous).inflate(-2, -2)
        pygame.draw.rect(self.screen, RENDEZVOUS, rrect, border_radius=4)
        label = self.font_cell.render("R", True, (255, 255, 255))
        self.screen.blit(label, label.get_rect(center=rrect.center))

        # Start cells: coloured outline in the robot's colour
        for i, p in enumerate(env.robot_starts):
            rect = self.cell_rect(*p).inflate(-4, -4)
            pygame.draw.rect(self.screen, ROBOT_COLORS[i % 4], rect, 2, border_radius=4)

    def draw_overlays(self):
        """Observer overview or strict team fog; neither affects robot knowledge."""
        cs = self.cell
        known = getattr(self.sim, "known_cells", None)
        if known is not None:
            fog = pygame.Surface((cs, cs), pygame.SRCALPHA)
            fog.fill((20, 22, 30, 255) if self.robot_view else (42, 56, 54, 52))
            for r in range(self.env.rows):
                for c in range(self.env.cols):
                    if (r, c) not in known:
                        self.screen.blit(fog, self.cell_rect(r, c))
        discovered = getattr(self.sim, "discovered", set())
        for r, c in discovered:
            rect = self.cell_rect(r, c)
            color = (200, 148, 75)
            # Outline discovered boundaries, not every cell in a table/wall.
            for neighbour, a, b in (
                    ((r - 1, c), rect.topleft, rect.topright),
                    ((r + 1, c), rect.bottomleft, rect.bottomright),
                    ((r, c - 1), rect.topleft, rect.bottomleft),
                    ((r, c + 1), rect.topright, rect.bottomright)):
                if neighbour not in discovered:
                    pygame.draw.line(self.screen, color, a, b, 1)

    def draw_robots(self):
        cs, goal = self.cell, self.env.rendezvous
        tint = pygame.Surface((cs, cs), pygame.SRCALPHA)

        for robot in self.sim.robots:
            color = ROBOT_COLORS[(robot.id - 1) % 4]
            # Trail: cells already visited, lightly tinted
            tint.fill((*color, 32))
            for (r, c) in robot.trail:
                self.screen.blit(tint, self.cell_rect(r, c))
            # Planned path: line through the cell centres
            if not robot.arrived and len(robot.path) >= 2:
                pygame.draw.lines(self.screen, color, False,
                                  [self.center(p) for p in robot.path], max(2, cs // 10))

        for robot in self.sim.robots:
            color = ROBOT_COLORS[(robot.id - 1) % 4]
            cx, cy = self.center(robot.pos)
            if robot.arrived:
                # Arrived robots cluster around R so they don't hide each other
                ang = math.pi / 2 * (robot.id - 1) + math.pi / 4
                cx += int(math.cos(ang) * cs * 0.22)
                cy += int(math.sin(ang) * cs * 0.22)
                radius = int(cs * 0.2)
            else:
                radius = int(cs * 0.36)
            ring = getattr(self.sim, "sensor_radius", None)
            if ring and not robot.arrived:
                reach = int((ring + 0.5) * cs)
                pygame.draw.polygon(self.screen, color,
                                    [(cx, cy - reach), (cx + reach, cy),
                                     (cx, cy + reach), (cx - reach, cy)], 1)
            if robot.arrived:
                pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), radius + 1)
                pygame.draw.circle(self.screen, color, (cx, cy), radius)
            else:
                # A compact delivery robot: wheelbase, rounded body and tray.
                body = pygame.Rect(0, 0, radius * 2, radius * 2)
                body.center = (cx, cy)
                pygame.draw.rect(self.screen, (47, 54, 53), body.inflate(5, -3), border_radius=3)
                pygame.draw.rect(self.screen, (255, 249, 230), body.inflate(2, 2), border_radius=4)
                pygame.draw.rect(self.screen, color, body, border_radius=4)
                pygame.draw.line(self.screen, (255, 243, 203),
                                 (cx - radius // 2, cy - radius + 3),
                                 (cx + radius // 2, cy - radius + 3), 2)
            if radius >= 6:
                num = self.font_label.render(str(robot.id), True, (255, 255, 255))
                self.screen.blit(num, num.get_rect(center=(cx, cy)))

    def draw_panel(self):
        x0 = self.grid_w
        pygame.draw.rect(self.screen, PANEL_BG, (x0, 0, PANEL_W, self.win_h))
        pad = x0 + 16

        def text(s, y, font=None, color=PANEL_TEXT):
            self.screen.blit((font or self.font).render(s, True, color), (pad, y))

        text("The Robot Diner", 14, self.font_big)
        text(f"map: {self.env.name or '-'}  ({self.env.rows}x{self.env.cols})", 46,
             self.font_small, PANEL_DIM)
        text("Speed", 134, self.font_small, PANEL_DIM)
        text("Algorithm", 196, self.font_small, PANEL_DIM)
        text("Heuristic", 258, self.font_small, PANEL_DIM)
        text("Weight (Weighted A* only)", 320, self.font_small, PANEL_DIM)
        text("Robots", 382, self.font_small, PANEL_DIM)

        # Live statistics from the simulation
        y = 448
        for key, value in self.sim.stats.items():
            text(f"{key}: {value}", y)
            y += 24

        if self.sim.done:
            text("All robots arrived!", y + 8, self.font, (120, 230, 160))
        elif self.sim.stalled:
            text("Stalled: robots are stuck", y + 8, self.font, (255, 140, 120))
        if self.notice:
            text(self.notice, self.win_h - 48, self.font_small, (255, 140, 120))
        text("SPACE play  S step  R reset  F view", self.win_h - 24, self.font_small, PANEL_DIM)

        mouse = pygame.mouse.get_pos()
        for btn in self.buttons:
            hot = btn.rect.collidepoint(mouse)
            pygame.draw.rect(self.screen, BUTTON_HOVER if hot else BUTTON, btn.rect, border_radius=6)
            label = self.font.render(btn.label(), True, PANEL_TEXT)
            self.screen.blit(label, label.get_rect(center=btn.rect.center))

    def render(self):
        self.screen.fill(PANEL_BG)
        self.draw_scene()
        # Sensor outlines and paths near an edge must not cover the header,
        # footer or control panel, particularly on the small example map.
        self.screen.set_clip((self.map_x, self.map_y, self.map_w, self.map_h))
        try:
            self.draw_map()
            self.draw_overlays()
            self.draw_robots()
        finally:
            self.screen.set_clip(None)
        self.draw_panel()
        pygame.display.flip()

    # ---- main loop ------------------------------------------------------------------
    def handle_event(self, e) -> bool:
        """Return False to quit."""
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            for btn in self.buttons:
                if btn.rect.collidepoint(e.pos):
                    btn.action()
        if e.type == pygame.KEYDOWN:
            k = e.key
            if k in (pygame.K_q, pygame.K_ESCAPE):
                return False
            elif k == pygame.K_SPACE:
                self.toggle_play()
            elif k in (pygame.K_s, pygame.K_RIGHT):
                self.step_once()
            elif k == pygame.K_r:
                self.rebuild()
            elif k == pygame.K_UP:
                self.change_speed(1)
            elif k == pygame.K_DOWN:
                self.change_speed(-1)
            elif k == pygame.K_a:
                self.change_algorithm(1)
            elif k == pygame.K_h:
                self.change_heuristic(1)
            elif k == pygame.K_f:
                self.toggle_view()
            elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.change_weight(1)
            elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.change_weight(-1)
            elif pygame.K_1 <= k <= pygame.K_4:
                self.n_robots = min(k - pygame.K_0, self.base_env.num_robots)
                self.rebuild()
        return True

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            dt = clock.tick(60) / 1000.0
            for e in pygame.event.get():
                running = self.handle_event(e) and running
            if self.playing:
                self.accum += dt
                interval = 1.0 / SPEEDS[self.speed_idx]
                while self.playing and self.accum >= interval:
                    self.accum -= interval
                    if not self._step_simulation():
                        break
                if self.sim.done or self.sim.stalled:
                    self.playing = False
            self.render()
        pygame.quit()


def main():
    p = argparse.ArgumentParser(description="Robot Diner visualizer")
    p.add_argument("--map", default=os.path.join("maps", "restaurant.txt"))
    p.add_argument("--robots", type=int, default=None, help="number of robots (default: all in the map)")
    p.add_argument("--algo", default="A*", choices=list(ALGORITHMS))
    p.add_argument("--heuristic", default="Manhattan", choices=list(HEURISTICS))
    p.add_argument("--weight", type=float, default=1.5)
    p.add_argument("--sensor-radius", type=int, default=2, help="Manhattan sensing radius (at least 1)")
    p.add_argument("--no-sharing", action="store_true", help="disable map sharing; keep traffic coordination")
    p.add_argument("--basic", action="store_true", help="use the original full-knowledge simulation")
    p.add_argument("--robot-view", action="store_true", help="hide unexplored cells; default shows the diner to the viewer")
    p.add_argument("--screenshot", help="headless: run --ticks steps, save a PNG and exit")
    p.add_argument("--ticks", type=int, default=0)
    args = p.parse_args()

    env = load_environment(args.map)
    factory = partial(BasicSimulation, defer_planning=True) if args.basic else partial(
        CooperativeSimulation, sensor_radius=args.sensor_radius,
        share_maps=not args.no_sharing, defer_planning=True)
    app = App(env, args.algo, args.heuristic, args.weight, args.robots,
              sim_factory=factory, robot_view=args.robot_view)
    if args.screenshot:
        for _ in range(args.ticks):
            app.sim.step()
        app.render()
        pygame.image.save(app.screen, args.screenshot)
        print(f"saved {args.screenshot}")
        pygame.quit()
    else:
        app.run()


if __name__ == "__main__":
    main()
