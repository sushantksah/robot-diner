
def effective_branching_factor(nodes_generated, depth):
    """
    Calculate the effective branching factor using binary search.
    Nodes generated excludes the starting node.
    """

    if depth <= 0:
        return None

    if nodes_generated < depth:
        raise ValueError("Invalid node count")

    target = nodes_generated + 1

    low = 1.0
    high = float(target)

    for i in range(100):
        mid = (low + high) / 2

        total = 1.0
        term = 1.0

        for j in range(depth):
            term *= mid
            total += term

            if total > target:
                break

        if total > target:
            high = mid
        else:
            low = mid

    return (low + high) / 2