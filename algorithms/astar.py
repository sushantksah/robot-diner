import heapq
from search_stats import effective_branching_factor

def astar(grid, start, goal, heuristic, return_stats=False):
    """
    grid: 2D list where 0 = free and 1 = obstacle
    start: starting position (row, col)
    goal: rendevvous point(row, col)
    heuristic: function such as manhattan or euclidean
    return_stats: whether to include search statistics

    returns a list of tuples representing the path from start to goal 
    """
    nodes_generated = 0
    nodes_expanded = 0

    def finish(path):
        """
        If return_stats=True, returns a tuple containing
        the path and search statistics.
        """
        if not return_stats:
            return path

        depth = len(path) - 1 if path is not None else None

        stats = {
            "nodes_generated": nodes_generated,
            "nodes_expanded": nodes_expanded,
            "depth": depth,
            "effective_branching_factor": (
                effective_branching_factor(nodes_generated, depth)
                if depth is not None else None
            )
        }
        return path, stats
    rows, cols = len(grid), len(grid[0])

    # Check that start and goal are valid
    for r, c in (start, goal):
        if not (0 <= r < rows and 0 <= c < cols):
            return None

        if grid[r][c] == 1:
            return None

    # initialize Frontier (min-heap) where each item: f_score, g_score, position)
    frontier = []
    heapq.heappush(frontier, (heuristic(start, goal), 0, start))

    explored = set() #visited nodes
    previous = {} # stores previous node 
    g_score = {start: 0} # stores the best cost froms start to each node 

    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    while frontier: 
        f, current_g, current = heapq.heappop(frontier) #remove node with lowest f(n)

        if current_g != g_score[current]: # Skip outdated entries
            continue
        if current in explored:  # skip if already explored
            continue
        explored.add(current) #add current node to explored set

        if current == goal: #check if goal state is reached
            path = [current]

            while current in previous: #get all the previous nodes to reconstruct the path
                current = previous[current]
                path.append(current) 
            path.reverse()
            return finish(path)  #return the path from start to goal 
        nodes_expanded += 1

        for dr, dc in directions: #check all the neighbors of the current node
            neighbor = (current[0] + dr, current[1] + dc)
            r, c = neighbor

            # Check grid boundaries
            if not (0 <= r < rows and 0 <= c < cols):
                continue

            # Check obstacles
            if grid[r][c] == 1:
                continue

        
            tentative_g = current_g + 1 #cost to reach neighbor from start

            #Check if a better path to neighbor has been found
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(frontier, (f_score, tentative_g, neighbor))
                nodes_generated += 1
                previous[neighbor] = current #store the previous node for path reconstruction
                explored.discard(neighbor) #allows for re-exploration of the neighbor if a better path is found

    return None # return None if no path is found

