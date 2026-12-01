"""
restaurant.py  --  builds the "Robot Diner" maps (Member 1).

INTUITION
---------
We want a map that LOOKS like a restaurant but still works as a path-planning
test bed. Picture it from above:

    ##########################
    #.CCCCCC.#...............#      kitchen (top-left): counters along the wall,
    #.1.....3#...............#      robots start here, two doors lead out
    #.2.....4.......R........#      (one east, one south)
    #####..###...............#
    #........................#
    ...  central TRACK  ...... R     <- wide free corridor across the middle,
    #........................#        the "preferred" route to the rendezvous R
    #.TT..TT..TT..TT..TT..TT.#
    #.TT..TT..TT..TT..TT..TT.#      dining rooms: 2x2 tables separated by aisles
    #........................#

The track is wide and the tables are separated by aisles, so there are always
ALTERNATIVE routes (the proposal asks for this: the track is preferred, not the
only way). Some table blocks are left out so there are open areas too.

The result is written in the plain handout format (0/1 grid), so any code that
reads the handout format can use these maps.

Run this file to (re)generate the map files:
    python restaurant.py
"""

import os

from environment import Environment, reachable_from


def make_restaurant(rows: int = 15, cols: int = 25, n_robots: int = 4) -> Environment:
    """Build a restaurant map of the given size with up to 4 robots in the kitchen."""
    if rows < 13 or cols < 20:
        raise ValueError("restaurant needs at least 13 rows and 20 columns")
    if not (1 <= n_robots <= 4):
        raise ValueError("n_robots must be 1..4")

    grid = [[0] * cols for _ in range(rows)]

    # --- 1. Outer walls ------------------------------------------------------
    for r in range(rows):
        grid[r][0] = grid[r][cols - 1] = 1
    for c in range(cols):
        grid[0][c] = grid[rows - 1][c] = 1

    # --- 2. Layout numbers ---------------------------------------------------
    mid = rows // 2                      # middle row of the central track
    track_rows = range(mid - 1, mid + 2)  # the track is 3 cells wide
    kh = max(3, rows // 4)               # kitchen interior height (rows 1..kh)
    kw = max(6, cols // 3)               # kitchen interior width  (cols 1..kw)

    # --- 3. Kitchen walls with two doors ---------------------------------------
    for c in range(1, kw + 2):           # south wall
        grid[kh + 1][c] = 1
    for r in range(1, kh + 2):           # east wall
        grid[r][kw + 1] = 1
    for c in (kw // 2, kw // 2 + 1):     # south door (opens toward the track)
        grid[kh + 1][c] = 0
    for r in (kh - 1, kh):               # east door (opens toward the dining room)
        grid[r][kw + 1] = 0

    # Counters / stoves along the top wall of the kitchen
    for c in range(2, kw):
        grid[1][c] = 1
    # A cooking island in the middle if the kitchen is tall enough
    if kh >= 5:
        for c in range(3, kw - 1):
            grid[3][c] = 1

    # --- 4. Dining tables: 2x2 blocks with 1-cell aisles between them ---------
    for br in range(1, rows - 2, 3):          # block top row (1, 4, 7, ...)
        for bc in range(1, cols - 2, 3):      # block left col (1, 4, 7, ...)
            if br + 1 > rows - 2 or bc + 1 > cols - 2:
                continue                       # would poke into the wall
            if not (br + 1 < track_rows.start or br > track_rows.stop - 1):
                continue                       # block would sit on the track
            if br <= kh + 2 and bc <= kw + 2:
                continue                       # keep the kitchen surroundings clear
            if ((br // 3) + (bc // 3)) % 4 == 3:
                continue                       # leave some open floor space
            for dr in (0, 1):
                for dc in (0, 1):
                    grid[br + dr][bc + dc] = 1

    # --- 5. Rendezvous point: on the track, near the entrance (east end) --------
    rendezvous = (mid, cols - 2)

    # --- 6. Robot start cells inside the kitchen -------------------------------
    starts = [(kh, 2), (kh, kw), (kh - 1, 2), (kh - 1, kw)][:n_robots]

    # --- 7. Safety net: turn any floor pocket that cannot reach R into wall ------
    reach = reachable_from(grid, rendezvous)
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 0 and (r, c) not in reach:
                grid[r][c] = 1
    for s in starts:
        if s not in reach:
            raise RuntimeError(f"robot start {s} cannot reach the rendezvous point")

    return Environment(rows, cols, grid, starts, rendezvous,
                       name=f"restaurant_{rows}x{cols}")


# The handout's own example, kept verbatim so the parser can be checked against it.
HANDOUT_EXAMPLE = """\
8 10          // The room has dimensions eight by ten
2             // there are N = 2 robots
2 1           // 1st robot initial position: point (2,1)
8 2           // 2nd robot initial position: point (8,2)
4 7           // the rendezvous point R has coordinates (4,7)
1000000001    // room points (0,7), (1,7), ... (9,7)
1100000011
0000000000
1000110001
1001111001
0001111000
0000110000    // room points (0,1), (1,1), ... (9,1)
1100000011    // room points (0,0), (1,0), ... (9,0)
"""


def write_all_maps(folder: str = "maps") -> None:
    """Write the example map and three restaurant sizes into `folder`."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "example.txt"), "w") as f:
        f.write(HANDOUT_EXAMPLE)
    sizes = {"restaurant_small": (13, 20), "restaurant": (15, 25), "restaurant_large": (25, 40)}
    for name, (r, c) in sizes.items():
        make_restaurant(r, c).save(os.path.join(folder, name + ".txt"))
        print(f"wrote {folder}/{name}.txt  ({r} x {c})")


if __name__ == "__main__":
    write_all_maps()
