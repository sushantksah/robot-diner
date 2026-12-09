# The Robot Diner
### Multi-Agent Robotic Pathfinding and Navigation Simulation

The Robot Diner is a multi-robot navigation and pathfinding simulation set in an autonomous restaurant environment.

The project explores how multiple autonomous robots can navigate a shared environment, discover obstacles, communicate with one another, avoid collisions, and dynamically recalculate routes using A* search algorithms.
## Quick Start
 
From the repository root (Python 3):
 
```bash
python -m pip install -r requirements.txt
python visualizer.py
```
 
A window opens showing the restaurant with the robots. Press **Space** to play or
pause, **S** to step one tick, **A** and **H** to change the algorithm and
heuristic, and **R** to reset. The full list of controls and command-line options
is under Getting Started below.
 
The Generative AI option is optional and needs an API key: copy `.env.example` to
`.env` and fill it in. Every other algorithm runs without it.
## Core Features - SUBJECT TO CHANGE
 
- **Multi-Agent Navigation:** Multiple autonomous robots navigating a shared grid environment.
- **Pathfinding Algorithms:** Implementation and comparison of Greedy Best-First Search, A*, Weighted A*, and Simplified Memory-Bounded A* (SMA*).
- **Heuristic Comparison:** Manhattan, Euclidean, custom, relaxed-problem-derived, and learned linear heuristics.
- **Partial Observability:** Robots operate with limited sensor ranges and incomplete knowledge of the environment.
- **Collaborative Mapping:** Robots communicate discovered obstacles and share environmental updates.
- **Collision Avoidance:** Robots coordinate movement to prevent collisions.
- **Dynamic Obstacles:** Obstacles can be added or removed between ticks (`sim.set_obstacle`), and robots update their maps and recalculate paths when they discover the change. Automatic moving customers are not implemented.
- **AI Path Comparison:** Integration with the Gemini API or an alternative LLM provider to compare AI-generated paths against traditional pathfinding algorithms.

## Environment

The simulation represents a restaurant with:

- A central kitchen.
- Dining areas and tables.
- A central navigation track with connecting corridors.
- Static obstacles such as walls, tables, and counters.
- Dynamic obstacles such as moving customers and restaurant staff.
- Multiple autonomous delivery robots.
- A designated common rendezvous point.

Robots begin at different positions and must navigate toward a shared rendezvous point while adapting to obstacles and information received from other robots.

## Technology Stack

Python, with Pygame for the visualization. The search algorithms, environment,
robot simulation, and tests also run without Pygame.

## Project Objectives

1. Implement and compare multiple search algorithms and heuristic functions.
2. Evaluate heuristic admissibility and consistency.
3. Simulate multiple robots operating under partial observability.
4. Implement real-time communication and collaborative obstacle discovery.
5. Demonstrate collision avoidance and dynamic path replanning.
6. Evaluate performance based on execution time, path optimality, scalability, and communication efficiency.
7. Compare traditional pathfinding approaches with AI-generated alternatives.

## Getting Started
 
From the repository root:
 
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python visualizer.py
```
 
The default view shows the full restaurant to the viewer: kitchen counters and
burners, dining tables and chairs, and the central service aisle. Unexplored tiles
are dimmed. Robots still have only their own partially observed maps; the viewer's
overview is never supplied to their planners. Press F or click the view button to
switch to the team-knowledge view, which hides unexplored cells behind opaque fog.
Press Space to play/pause, S to step, R to reset, A to change algorithm,
H to change heuristic, and 1–4 to change robot count.
Up/Down change speed; +/- change the Weighted A* weight.
 
```bash
python visualizer.py --map maps/restaurant_large.txt --robots 4 --sensor-radius 1
python visualizer.py --algo "Weighted A*" --weight 1.5
python visualizer.py --no-sharing
python visualizer.py --robot-view
python visualizer.py --basic
python visualizer.py --screenshot /tmp/robot-diner.png --ticks 15
```
 
`--no-sharing` disables map sharing but retains robot position exchange for
traffic safety. `--basic` selects the original full-knowledge simulation for
comparison. Screenshots use a headless display and do not open a window.
 
To run the cooperative simulation without installing Pygame:
 
```bash
python3 cooperative_simulation.py --robots 4 --sensor-radius 1
python3 cooperative_simulation.py --no-sharing --max-ticks 1000
```
 
The headless command prints measurements and returns a nonzero exit status if
the robots stall or exceed the tick limit. To run the tests (needs `pip install pytest` and the packages in `requirements.txt`):
 
```bash
python3 -m pytest tests/test_environment.py -q
```
 
Tests that exercise the `Generative AI` algorithm need a Gemini or OpenRouter key
in `.env` (see below) and fail without one.
 
To compare shared-information cooperative runs across all non-GenAI algorithm
and heuristic combinations:
 
```bash
python3 plotting.py --maps maps/example.txt --output cooperative-metrics.png
```
 
Every run enables map sharing. The chart compares arrival rate, ticks, moves,
map messages and cells shared, waits, planning time, and known cells. Use
`--algorithms "A*" "Greedy"` and `--heuristics Manhattan Euclidean` to select a
subset; `Generative AI` is excluded. Larger maps and more robots can take
longer because every algorithm/heuristic pair runs a complete simulation.
 
## Environment and Communication Experiments
 
```bash
python environment_experiments.py
python environment_experiments.py --no-plots
```
 
Runs the cooperative simulation (A* with Manhattan) across map sizes, obstacle
densities, robot counts, map sharing on/off, and sensor radii. Results are written
to `results/` as CSV files (`size`, `density`, `robots`, `sharing`, `sensor`) and,
unless `--no-plots` is given, as `fig_*.png` charts made by `experiment_plots.py`.
The three restaurant sizes use the shipped files in `maps/`; random maps use fixed
seeds, so the numbers are repeatable. The whole run takes a few seconds.
 
## Robot Intelligence and Communication (Member 3)
 
`robot.py` gives each robot an independent local map: -1 unknown, 0 free, 1
obstacle. The known goal coordinate and map dimensions are public. Planning
treats unknown cells as free; only local sensing and peer updates reveal walls.
Sensors cover a Manhattan-radius neighbourhood (default 2, minimum 1), without
line-of-sight occlusion. A robot senses before movement and from its new position
after movement. A newly discovered obstacle on its path triggers replanning
through the selected search algorithm.
 
`cooperative_simulation.py` supplies `CooperativeSimulation`, implementing the
same display interface as `BasicSimulation`. A shared-memory communication bus
delivers timestamped map observations to peers. Updates the recipient already
knows are suppressed; stale reports cannot overwrite newer observations.
The visualization's exploration overlay shows the union of team knowledge,
while each robot's planner reads only its own local map. Switching display modes
does not reset or alter the simulation. Restaurant decorations are inferred only
for maps matching the generated layouts and do not change obstacle footprints,
move costs, or the available routes.
 
The traffic controller selects a leader whose path avoids the current positions
of its peers, and reserves that route until arrival or replanning. Other robots
can move concurrently outside the reserved route. Leadership rotates between
reservations. Moves are applied together and cannot enter cells occupied at the
start of a tick or already claimed by a peer. This prevents cell collisions and
head-on edge swaps, including in narrow corridors. It is a conservative policy:
it can require waiting or detours and does not optimize joint makespan or
guarantee globally shortest multi-robot routes.
 
The common rendezvous represents a gathering area. Arrived robots leave the
traffic grid and may share the goal coordinate, matching the baseline's rule.
If no movement or new knowledge occurs for 12 ticks, the simulation reports a
stall rather than running forever. Permanently unreachable goals cannot finish.
 
For controlled environmental-change experiments, call
`sim.set_obstacle((row, col), blocked=True)` between ticks; use `False` to remove
an obstacle. This changes only the true world, so robots learn it through their
sensors and communication. Starts, the goal, and occupied cells are protected.
The hook resumes a stalled simulation, but a change beyond every sensor's range
is not automatically discovered. Reset restarts robots and clears their maps and
counters while retaining the world's current obstacles. Automatic moving
customers and an obstacle-editing UI are not implemented.
 
`sim.metrics` provides numeric values for Member 4: ticks, arrivals, total moves,
per-robot path costs (moves), waiting robot-ticks, planning calls and milliseconds,
replans, messages, delivered map cells, and team-known cell count. Replans count
all planning attempts after a robot's first, including failed traffic detours.
One message is one nonempty map-update batch to one peer; `cells_shared` counts
cell entries delivered across those batches. These communication counters exclude
the position/reservation exchange used for traffic coordination. Planning time
covers search and planning-grid construction, not the whole simulation tick.

## Project Status

Implemented: map parsing and restaurant generation; A*, Greedy Best-First, Weighted A* and SMA*; Manhattan, Euclidean, relaxed, custom and learned heuristics; Pygame visualization; partial-observation robot coordination with map sharing, traffic control and replanning; Gemini path comparison; and environment/communication experiments.

The project is being developed as part of a term project focused on multi-agent path planning using A* algorithms.
