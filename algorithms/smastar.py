from math import ceil
from search_stats import effective_branching_factor

# Define the Node class
class Node:
    def __init__(self, position, g, f, parent=None):
        self.position = position
        self.g = g  # Cost from start to this node
        self.f = f  # Total cost to goal (g + h)
        self.parent = parent
        self.children = {}
        self.forgotten = {}
        self.expanded = False


def smastar(grid, start, goal, heuristic, max_memory=50, return_stats=False):
    """
    Implements the SMA* (Simplified Memory-Bounded A*) algorithm to find the shortest path from start to goal in a grid.

    AI disclosure: ChatGPT was used to assist with planning the structure of this algorithm.

    Parameters:
    - grid: 2D list where 0 = free and 1 = obstacle
    -start: starting position (row, col)
    - goal: rendevvous point(row, col)
    - heuristic: function such as manhattan or euclidean
    - max_memory: An integer representing the maximum number of nodes to keep in memory
    - return_stats: A boolean indicating whether to return search statistics

    Returns:
    - returns a list of tuples representing the path from start to goal; Returns None if no path is found or if the memory limit is exceeded.
    """
    nodes_generated = 0
    nodes_expanded = 0
    nodes_evicted = 0

    def finish(path):
        if not return_stats:
            return path

        depth = len(path) - 1 if path is not None else None

        stats = {
            "nodes_generated": nodes_generated,
            "nodes_expanded": nodes_expanded,
            "nodes_evicted": nodes_evicted,
            "depth": depth,
            "effective_branching_factor": (
                effective_branching_factor(nodes_generated, depth)
                if depth is not None else None
            )
        }
        return path, stats

    # Validate memory limit
    if not isinstance(max_memory, int) or max_memory < 1:
        raise ValueError("Memory limit must be a positive integer")
    
    rows, cols = len(grid), len(grid[0])

    # Check that start and goal are valid
    for r, c in (start, goal):
        if not (0 <= r < rows and 0 <= c < cols):
            return finish(None)
    
        if grid[r][c] == 1:
            return finish(None)

    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    # Initialize starting node
    # Every move costs one whole step. Round lower bounds up to that cost
    # resolution so fractional heuristics do not cause repeated eviction and
    # regeneration between scores that cannot represent different path costs.
    # For admissible heuristics this remains an admissible lower bound.
    root = Node(start, 0, ceil(heuristic(start, goal)))

    memory = [root] # List to store nodes in memory

    # Update f-scores of parent nodes
    def backup(node):
        while node is not None:
            if node.expanded:
                scores = [
                    child.f
                    for child in node.children.values()
                ]
                scores += list(node.forgotten.values())

                node.f = min(scores, default=float("inf")) 
            node = node.parent

    # Main search loop
    while memory:
        candidates = []

        # Find available nodes and forgotten successors
        for node in memory:
            if not node.expanded:
                candidates.append((node.f, -node.g, 0, node, None)) #append node to candidates list

            for position, cost in node.forgotten.items(): 
                candidates.append((cost, -(node.g + 1), 1, node, position) ) # append forgotten successors to candidates list

        if not candidates:
            return finish(None)

        # Select the most promising candidate
        f, depth, kind, current, position = min(candidates, key=lambda item: (item[0], item[1], item[2])) 

        # No remaining feasible paths
        if f == float("inf"):
            return finish(None)

        # Expand a node that is already in memory
        if position is None:

            # Check if goal is reached
            if current.position == goal:

                path = []

                while current is not None:
                    path.append(current.position)
                    current = current.parent
                path.reverse()
                return finish(path)
            
            current.expanded = True

            # Check if the path can fit in max_memory
            if current.g >= max_memory - 1:
                backup(current)
                continue

            # Find ancestors to prevent cycles
            ancestors = set()
            ancestor = current

            while ancestor is not None:
                ancestors.add(ancestor.position) 
                ancestor = ancestor.parent

            nodes_expanded += 1

            # Examine neighboring positions
            for dr, dc in directions:
                neighbor = (current.position[0] + dr, current.position[1] + dc)
                r, c = neighbor

                # Check grid boundaries
                if not (0 <= r < rows and 0 <= c < cols):
                    continue

                # Check obstacles
                if grid[r][c] == 1:
                    continue

                # Prevent cycles
                if neighbor in ancestors:
                    continue

                tentative_g = current.g + 1 #cost to reach neighbor from start
                f = max(tentative_g + ceil(heuristic(neighbor, goal)), current.f)

                # Store successor information
                current.forgotten[neighbor] = f
                nodes_generated += 1

            backup(current)
            continue # skip to next iteration of the while loop

        #Generate or regenerate a successor
        child = Node(position, current.g + 1,f,current)

        del current.forgotten[position] #delete the position from the forgotten dictionary since it is now being expanded

        current.children[position] = child #move the child node to the children dictionary of the current node

        memory.append(child) #add the child node to the memory list

        # Remove worst leaf if memory limit is exceeded
        if len(memory) > max_memory:

            leaves = [
                node for node in memory
                if not node.children and node is not root
            ]

            worst = max(
                leaves,
                key=lambda node: (node.f, -node.g)
            )

            parent = worst.parent

            # Remember the removed node's cost
            parent.forgotten[worst.position] = worst.f

            # Remove the node
            del parent.children[worst.position]

            memory.remove(worst)
            nodes_evicted += 1

            # Update parent's f-score
            backup(parent)

        backup(current)

    return finish(None)

        




