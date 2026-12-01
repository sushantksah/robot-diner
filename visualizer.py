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

Controls (mouse buttons in the right panel, or keys):
    SPACE        play / pause            S or RIGHT   one step
    R            reset                   UP / DOWN    faster / slower
    A            next algorithm          H            next heuristic
    1 2 3 4      number of robots        + / -        Weighted A* weight
    Q or ESC     quit

Headless screenshot (for the report / testing, needs no display):
    python visualizer.py --screenshot out.png --ticks 15
"""

import argparse
import math
import os
import sys
from collections import deque

# The headless flag must be applied BEFORE pygame is imported/initialised.
if "--screenshot" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from environment import Environment, load_environment
from simulation import ALGORITHMS, HEURISTICS, BasicSimulation

# --------------------------------------------------------------------------
# Look and feel (Okabe-Ito colour-blind-friendly palette for the robots)
# --------------------------------------------------------------------------
FLOOR_A = (246, 241, 232)
FLOOR_B = (240, 234, 223)
WALL = (58, 60, 72)
TABLE = (166, 118, 74)
TABLE_TOP = (190, 142, 96)
RENDEZVOUS = (0, 158, 115)
PANEL_BG = (30, 32, 40)
PANEL_TEXT = (230, 232, 238)
PANEL_DIM = (150, 155, 168)
BUTTON = (58, 62, 78)
BUTTON_HOVER = (80, 86, 108)
ROBOT_COLORS = [(213, 94, 0), (0, 114, 178), (204, 121, 167), (230, 159, 0)]

PANEL_W = 280
MAX_GRID_W, MAX_GRID_H = 900, 640
SPEEDS = [1, 2, 4, 8, 15, 30]  # ticks per second


class Button:
    """A clickable rectangle. `label` is a function so the text can change (Play/Pause)."""

    def __init__(self, rect, label, action):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action


class App:
    def __init__(self, env: Environment, algorithm="A*", heuristic="Manhattan",
                 weight=1.5, robots=None, sim_factory=BasicSimulation):
        self.base_env = env                       # the full map (all robots)
        self.algorithm = algorithm
        self.heuristic = heuristic
        self.weight = weight
        self.n_robots = robots or env.num_robots
        self.sim_factory = sim_factory            # Member 3 can pass their own simulation class
        self.speed_idx = 2
        self.playing = False
        self.accum = 0.0                          # time since last tick

        # Pixel sizes depend on the map so big maps still fit on screen.
        self.cell = max(10, min(40, MAX_GRID_W // env.cols, MAX_GRID_H // env.rows))
        self.grid_w = env.cols * self.cell
        self.grid_h = env.rows * self.cell
        self.win_w = self.grid_w + PANEL_W
        self.win_h = max(self.grid_h, 640)

        pygame.init()
        pygame.display.set_caption(f"The Robot Diner - {env.name or 'map'}")
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        self.font_big = pygame.font.Font(None, 32)
        self.font = pygame.font.Font(None, 23)
        self.font_small = pygame.font.Font(None, 18)
        self.font_cell = pygame.font.Font(None, max(14, int(self.cell * 0.7)))

        self._wall_cells = self._find_walls()
        self.buttons = self._build_buttons()
        self.rebuild()

    # ---- simulation management ---------------------------------------------
    def rebuild(self):
        """(Re)create the simulation from the current settings, paused at tick 0."""
        env = self.base_env.with_robots(self.n_robots)
        self.env = env
        self.sim = self.sim_factory(env, self.algorithm, self.heuristic, self.weight)
        self.playing = False
        self.accum = 0.0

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

    # ---- controls -------------------------------------------------------------
    def _cycle(self, names, current, step):
        keys = list(names)
        return keys[(keys.index(current) + step) % len(keys)]

    def toggle_play(self):
        if not (self.sim.done or self.sim.stalled):
            self.playing = not self.playing

    def step_once(self):
        self.playing = False
        self.sim.step()

    def change_algorithm(self, step):
        self.algorithm = self._cycle(ALGORITHMS, self.algorithm, step)
        self.rebuild()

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
        return b

    # ---- drawing ------------------------------------------------------------------
    def center(self, pos):
        """Pixel centre of cell (row, col)."""
        return (pos[1] * self.cell + self.cell // 2, pos[0] * self.cell + self.cell // 2)

    def draw_map(self):
        cs, env = self.cell, self.env
        for r in range(env.rows):
            for c in range(env.cols):
                rect = pygame.Rect(c * cs, r * cs, cs, cs)
                if env.grid[r][c] == 0:
                    pygame.draw.rect(self.screen, FLOOR_A if (r + c) % 2 == 0 else FLOOR_B, rect)
                elif (r, c) in self._wall_cells:
                    pygame.draw.rect(self.screen, WALL, rect)
                else:  # a table: darker base with a lighter top
                    pygame.draw.rect(self.screen, TABLE, rect)
                    pygame.draw.rect(self.screen, TABLE_TOP, rect.inflate(-6, -6), border_radius=3)

        # Rendezvous point: green tile with an R
        rrect = pygame.Rect(env.rendezvous[1] * cs, env.rendezvous[0] * cs, cs, cs)
        pygame.draw.rect(self.screen, RENDEZVOUS, rrect)
        label = self.font_cell.render("R", True, (255, 255, 255))
        self.screen.blit(label, label.get_rect(center=rrect.center))

        # Start cells: coloured outline in the robot's colour
        for i, p in enumerate(env.robot_starts):
            rect = pygame.Rect(p[1] * cs, p[0] * cs, cs, cs).inflate(-4, -4)
            pygame.draw.rect(self.screen, ROBOT_COLORS[i % 4], rect, 2, border_radius=4)

    def draw_overlays(self):
        """Optional extras: fog of war and discovered obstacles (if the sim provides them)."""
        cs = self.cell
        known = getattr(self.sim, "known_cells", None)
        if known is not None:
            fog = pygame.Surface((cs, cs), pygame.SRCALPHA)
            fog.fill((20, 22, 30, 150))
            for r in range(self.env.rows):
                for c in range(self.env.cols):
                    if (r, c) not in known:
                        self.screen.blit(fog, (c * cs, r * cs))
        for (r, c) in getattr(self.sim, "discovered", ()):
            pygame.draw.rect(self.screen, (255, 90, 30), (c * cs, r * cs, cs, cs), 3)

    def draw_robots(self):
        cs, goal = self.cell, self.env.rendezvous
        tint = pygame.Surface((cs, cs), pygame.SRCALPHA)

        for robot in self.sim.robots:
            color = ROBOT_COLORS[(robot.id - 1) % 4]
            # Trail: cells already visited, lightly tinted
            tint.fill((*color, 50))
            for (r, c) in robot.trail:
                self.screen.blit(tint, (c * cs, r * cs))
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
                pygame.draw.circle(self.screen, color, (cx, cy), int((ring + 0.5) * cs), 1)
            pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), radius + 2)
            pygame.draw.circle(self.screen, color, (cx, cy), radius)
            if radius >= 8:
                num = self.font_small.render(str(robot.id), True, (255, 255, 255))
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
        text("SPACE play  S step  R reset  Q quit", self.win_h - 24, self.font_small, PANEL_DIM)

        mouse = pygame.mouse.get_pos()
        for btn in self.buttons:
            hot = btn.rect.collidepoint(mouse)
            pygame.draw.rect(self.screen, BUTTON_HOVER if hot else BUTTON, btn.rect, border_radius=6)
            label = self.font.render(btn.label(), True, PANEL_TEXT)
            self.screen.blit(label, label.get_rect(center=btn.rect.center))

    def render(self):
        self.screen.fill(PANEL_BG)
        self.draw_map()
        self.draw_robots()
        self.draw_overlays()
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
                while self.accum >= interval:
                    self.accum -= interval
                    self.sim.step()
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
    p.add_argument("--screenshot", help="headless: run --ticks steps, save a PNG and exit")
    p.add_argument("--ticks", type=int, default=0)
    args = p.parse_args()

    env = load_environment(args.map)
    app = App(env, args.algo, args.heuristic, args.weight, args.robots)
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
