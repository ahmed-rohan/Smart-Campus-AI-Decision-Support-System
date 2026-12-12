# Module 5: Search & Navigation Module
# Computes campus routes on the 13-location campus graph from the project diagram.
# Policy:
# - BFS: unweighted route problems
# - A*: weighted route problems when a heuristic is available
# - UCS: fallback for weighted route problems without a heuristic

import math
import heapq
from collections import deque

# Exact (x, y) coordinates from the weighted campus graph diagram
NODE_COORDS = {
    "Main_Gate": (0, 4),
    "Bus_Stop": (0, 1),
    "Medical_Center": (1, 1),
    "Hostel": (2, 0),
    "Parking": (2, 4),
    "Admin_Block": (3, 5),
    "Cafeteria": (4, 1),
    "Library": (6, 2),
    "Student_Services": (6, 5),
    "Science_Block": (7, 1),
    "Exam_Hall": (8, 5),
    "AI_Lab": (9, 2),
    "Seminar_Room": (10, 4),
}

# Exact weighted undirected campus graph (13 nodes, 19 edges)
CAMPUS_GRAPH = {
    "Main_Gate": {"Admin_Block": 4, "Parking": 2, "Bus_Stop": 1, "Hostel": 5},
    "Bus_Stop": {"Main_Gate": 1, "Parking": 2, "Medical_Center": 2},
    "Medical_Center": {"Bus_Stop": 2, "Hostel": 3},
    "Hostel": {"Main_Gate": 5, "Medical_Center": 3, "Cafeteria": 2},
    "Parking": {"Main_Gate": 2, "Bus_Stop": 2, "Science_Block": 3},
    "Admin_Block": {"Main_Gate": 4, "Student_Services": 1, "Exam_Hall": 2},
    "Cafeteria": {"Hostel": 2, "Library": 2, "Science_Block": 3},
    "Library": {"Student_Services": 2, "Cafeteria": 2, "AI_Lab": 3},
    "Student_Services": {"Admin_Block": 1, "Library": 2},
    "Science_Block": {
        "Parking": 3,
        "Cafeteria": 3,
        "AI_Lab": 1,
        "Exam_Hall": 3,
        "Seminar_Room": 2,
    },
    "Exam_Hall": {"Admin_Block": 2, "Science_Block": 3, "Seminar_Room": 1},
    "AI_Lab": {"Library": 3, "Science_Block": 1},
    "Seminar_Room": {"Exam_Hall": 1, "Science_Block": 2},
}


def euclidean_heuristic(node_a, node_b):
    """
    Calculates straight-line (Euclidean) distance between two campus locations
    using their (x, y) coordinates. Used as the heuristic for A* search.
    """
    x1, y1 = NODE_COORDS[node_a]
    x2, y2 = NODE_COORDS[node_b]
    return round(math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2), 2)


def bfs_search(start, goal):
    """
    Breadth-First Search (BFS) for unweighted campus routing.
    Finds the route with the fewest number of hops.
    """
    queue = deque([(start, [start])])
    visited = {start}

    while queue:
        current, path = queue.popleft()
        if current == goal:
            return path, len(path) - 1

        for neighbor in CAMPUS_GRAPH[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return None, None


def ucs_search(start, goal):
    """
    Uniform Cost Search (UCS) for weighted routing without a heuristic.
    Finds the lowest total weight path using a priority queue.
    """
    priority_queue = [(0, start, [start])]
    visited = set()

    while priority_queue:
        cost, current, path = heapq.heappop(priority_queue)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            return path, cost

        for neighbor, weight in CAMPUS_GRAPH[current].items():
            if neighbor not in visited:
                heapq.heappush(priority_queue, (cost + weight, neighbor, path + [neighbor]))

    return None, None


def astar_search(start, goal):
    """
    A* Search for weighted campus routing when a heuristic is available.
    Uses f(n) = g(n) + h(n) where h(n) is the Euclidean distance.
    """
    start_h = euclidean_heuristic(start, goal)
    priority_queue = [(start_h, 0, start, [start])]
    visited = set()

    while priority_queue:
        _, g_cost, current, path = heapq.heappop(priority_queue)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            return path, g_cost

        for neighbor, weight in CAMPUS_GRAPH[current].items():
            if neighbor not in visited:
                new_g = g_cost + weight
                new_f = new_g + euclidean_heuristic(neighbor, goal)
                heapq.heappush(priority_queue, (new_f, new_g, neighbor, path + [neighbor]))

    return None, None


def find_campus_route(start, goal, weighted=True, use_heuristic=True):
    """
    Selects the right search algorithm based on project policy:
    - Unweighted -> BFS
    - Weighted with heuristic -> A*
    - Weighted without heuristic -> UCS
    Validates locations and returns the route details dictionary.
    """
    if start not in CAMPUS_GRAPH:
        raise ValueError(f"Unknown start location '{start}'.")
    if goal not in CAMPUS_GRAPH:
        raise ValueError(f"Unknown destination '{goal}'.")

    if not weighted:
        algorithm = "BFS (Unweighted)"
        path, cost = bfs_search(start, goal)
        cost_label = f"{cost} hops"
    elif use_heuristic:
        algorithm = "A* (Weighted + Heuristic)"
        path, cost = astar_search(start, goal)
        cost_label = f"{cost} units"
    else:
        algorithm = "UCS (Weighted Fallback)"
        path, cost = ucs_search(start, goal)
        cost_label = f"{cost} units"

    return {
        "algorithm": algorithm,
        "start": start,
        "destination": goal,
        "path": path,
        "cost": cost_label,
    }
