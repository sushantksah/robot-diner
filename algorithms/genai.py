"""
This is really slow, often generates paths that go into obstacles and thus 
require recalculation, wastes a lot of API requests, freezes while waiting
for a response, and is unlikely to find the optimal path.
"""
from importlib.resources import path
import json
import requests
import os

from google import genai
from google.genai import types
from google.genai import errors

client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=5,
            initial_delay=1.0,
            max_delay=60.0,
            exp_base=2.0,
            jitter=0.5,
            http_status_codes=[429, 503],
        )
    )
)

def validate_path(path, grid, start, goal):
    """
    Validates that the path returned by OpenRouter is valid on the given grid.
    Parameters:
        - path
        - grid
        - start
        - goal

    Returns:
        - True if the path is valid, False otherwise.
    """

    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    if not path or (path[0][0] != start[0] or path[0][1] != start[1]) or (path[-1][0] != goal[0] or path[-1][1] != goal[1]):
        print(f"Path does not start or end at the correct positions. Start: {start}, Goal: {goal}, Path: {path}")
        return False

    for i in range(len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i + 1]

        # is next step outside of grid or on an obsctacle?
        if not (0 <= x2 < len(grid) and 0 <= y2 < len(grid[0])) or grid[x2][y2] == 1:
            print(f"Path goes out of bounds or into an obstacle at {(x2, y2)}.")
            return False

        # is next step a valid move (4-neighbor)
        if (x2 - x1, y2 - y1) not in directions:
            print(f"Invalid move at {(x1, y1)} -> {(x2, y2)}.")
            return False

    # otherwise path must be valid
    return True

def gemini_path(grid, start, goal):
    """
        AI disclosure: ChatGPT was used to engineer the prompt sent to Gemini API.

        Parameters:
            - grid: 2D list where 0 = free and 1 = obstacle
            -start: starting position (row, col)
            - goal: rendevvous point(row, col)
        
        Returns:
            - returns a list of tuples representing the path from start to goal; Returns None if Gemini returns an invalid response.
    """
    model = os.getenv("GEMINI_MODEL")

    prompt = (
        "Find a valid shortest path on this 4-neighbor grid. Coordinates are "
        "(row, column), with row 0 at the top. Grid values are 0 for traversable "
        "and 1 for blocked. Return only a JSON object with a 'path' property "
        "containing coordinates as [[row, column], ...]. Include both endpoints.\n"
        f"Grid: {json.dumps(grid)}\n"
        f"Start: {json.dumps(start)}\n"
        f"Goal: {json.dumps(goal)}"
    )
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
        )
    except errors.ClientError as e:
        print(f"Gemini API request failed: {e}") #probs error 429
        return None

    return "\n".join(response.text.splitlines()[1:-1]) # gemini appends ```json/``` to start/end so remove those lines



def genai_path(grid, start, goal, model):
    response = None
    if model == "Gemini":
        response = gemini_path(grid, start, goal)
    elif model == "OpenRouter":
        response = openrouter_path(grid, start, goal)

    if response is None:
        return None

    try:
        json.loads(response)
        
    except json.JSONDecodeError:
        # if response isn't valid
        return None
        
    path = tuple(tuple(coord) for coord in json.loads(response).get("path"))
    if validate_path(path, grid, start, goal):
        path = None

    stats = {"depth": len(path) if path else None, "nodes_generated": 0, "nodes_expanded": 0, "nodes_evicted": 0, "effective_branching_factor": 0} # can't really tell what nodes it expanded 
    return path, stats
    

def openrouter_path(grid, start, goal): 
    """
        AI disclosure: ChatGPT was used to engineer the prompt sent to the OpenRouter API.

        Parameters:
            - grid: 2D list where 0 = free and 1 = obstacle
            -start: starting position (row, col)
            - goal: rendevvous point(row, col)
        
        Returns:
            - returns a list of tuples representing the path from start to goal; Returns None if OpenRouter returns an invalid response.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL")
    if not api_key or not model:
        raise RuntimeError(
            "OpenRouter requires OPENROUTER_API_KEY and MODEL in the environment or .env")

    prompt = (
        "Find a valid shortest path on this 4-neighbor grid. Coordinates are "
        "(row, column), with row 0 at the top. Grid values are 0 for traversable "
        "and 1 for blocked. Return only a JSON object with a 'path' property "
        "containing coordinates as [[row, column], ...]. Include both endpoints.\n"
        f"Grid: {json.dumps(grid)}\n"
        f"Start: {json.dumps(start)}\n"
        f"Goal: {json.dumps(goal)}"
    )


    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        data=json.dumps({
            "model": model,
            "messages": [
                {
                "role": "user",
                "content": prompt
                }
            ],
            "reasoning": {"enabled": False}
        })
    )

    response = response.json().get("choices", [{}])[0].get("message", {}).get("content", "")

    return response