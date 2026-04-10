import time
from collections import deque
import heapq
import math
import networkx as nx
import matplotlib.pyplot as plt

# -----------------------------
# Campus Graph and Coordinates
# -----------------------------
campus_graph = {
    "Entrance": ["Admin", "Library"],
    "Admin": ["Entrance", "Lab1", "Lab2"],
    "Library": ["Entrance", "Lab3"],
    "Lab1": ["Admin", "Lab4"],
    "Lab2": ["Admin", "Lab4"],
    "Lab3": ["Library", "Lab5"],
    "Lab4": ["Lab1", "Lab2", "Lab6"],
    "Lab5": ["Lab3", "Lab6"],
    "Lab6": ["Lab4", "Lab5", "ClassroomA"],
    "ClassroomA": ["Lab6", "ClassroomB"],
    "ClassroomB": ["ClassroomA"]
}

coordinates = {
    "Entrance": (0, 0),
    "Admin": (1, 2),
    "Library": (2, 1),
    "Lab1": (2, 3),
    "Lab2": (2, 2),
    "Lab3": (3, 1),
    "Lab4": (3, 3),
    "Lab5": (4, 1),
    "Lab6": (4, 3),
    "ClassroomA": (5, 3),
    "ClassroomB": (6, 3)
}

# -----------------------------
# Algorithms
# -----------------------------
# BFS
def bfs(graph, start, goal):
    queue = deque([[start]])
    visited = set()
    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == goal:
            return path
        if node not in visited:
            visited.add(node)
            for neighbor in graph.get(node, []):
                queue.append(path + [neighbor])
    return None

# DFS
def dfs(graph, start, goal):
    stack = [[start]]
    visited = set()
    while stack:
        path = stack.pop()
        node = path[-1]
        if node == goal:
            return path
        if node not in visited:
            visited.add(node)
            for neighbor in graph.get(node, []):
                stack.append(path + [neighbor])
    return None

# Heuristic
def heuristic(a, b, coordinates):
    x1, y1 = coordinates[a]
    x2, y2 = coordinates[b]
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

# A*
def a_star(graph, start, goal, coordinates):
    open_list = []
    heapq.heappush(open_list, (0, start))
    came_from = {}
    g_score = {node: float('inf') for node in graph}
    g_score[start] = 0
    f_score = {node: float('inf') for node in graph}
    f_score[start] = heuristic(start, goal, coordinates)
    closed_set = set()

    while open_list:
        current = heapq.heappop(open_list)[1]
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        closed_set.add(current)

        for neighbor in graph.get(current, []):
            if neighbor in closed_set:
                continue
            tentative_g = g_score[current] + 1
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal, coordinates)
                heapq.heappush(open_list, (f_score[neighbor], neighbor))
    return None

# -----------------------------
# Visualization
# -----------------------------
def visualize_graph(graph, path=None, title="Graph"):
    G = nx.Graph()
    for node in graph:
        for neighbor in graph[node]:
            G.add_edge(node, neighbor)
    pos = nx.spring_layout(G, seed=42)
    node_colors = []
    for node in G.nodes():
        if path and node == path[0]:
            node_colors.append("green")   # start
        elif path and node == path[-1]:
            node_colors.append("blue")    # goal
        else:
            node_colors.append("lightblue")
    plt.figure(figsize=(8, 6))
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=2000, font_size=10)
    if path and len(path) > 1:
        edges = list(zip(path, path[1:]))
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=4, edge_color="red")
    plt.title(title)
    plt.show()

# -----------------------------
# AI Agent
# -----------------------------
class SmartAgent:
    def find_path(self, graph, coordinates, start, goal):
        paths = {
            "BFS": bfs(graph, start, goal),
            "DFS": dfs(graph, start, goal),
            "A*": a_star(graph, start, goal, coordinates)
        }
        best_algo = min(paths, key=lambda k: len(paths[k]) if paths[k] else float('inf'))
        return paths[best_algo], best_algo

# -----------------------------
# Main Program (Run multiple times)
# -----------------------------
while True:
    print("\nAvailable Locations:")
    for node in campus_graph:
        print("-", node)

    start = input("Enter Source: ")
    goal = input("Enter Destination: ")

    if start not in campus_graph or goal not in campus_graph:
        print("Invalid locations!")
        continue

    blocked_input = input("Enter blocked edges (comma-separated, e.g., Lab2-Lab4,Lab5-Lab6), or press Enter for none: ")
    blocked_edges = []
    if blocked_input.strip():
        for edge in blocked_input.split(","):
            u, v = edge.split("-")
            blocked_edges.append((u.strip(), v.strip()))

    # Make a temporary copy of graph for this run
    temp_graph = {k: v.copy() for k, v in campus_graph.items()}
    for u, v in blocked_edges:
        if v in temp_graph.get(u, []):
            temp_graph[u].remove(v)
        if u in temp_graph.get(v, []):
            temp_graph[v].remove(u)

    # Compute paths
    t1 = time.time()
    bfs_path = bfs(temp_graph, start, goal)
    t2 = time.time()
    t3 = time.time()
    dfs_path = dfs(temp_graph, start, goal)
    t4 = time.time()
    t5 = time.time()
    astar_path = a_star(temp_graph, start, goal, coordinates)
    t6 = time.time()

    # Print results
    print("\n--- RESULTS ---")
    print("BFS Path:", bfs_path, "Time:", round(t2 - t1, 6))
    print("DFS Path:", dfs_path, "Time:", round(t4 - t3, 6))
    print("A* Path:", astar_path, "Time:", round(t6 - t5, 6))

    # AI Agent
    agent = SmartAgent()
    best_path, algo_used = agent.find_path(temp_graph, coordinates, start, goal)
    print("\n🤖 AI Agent selected:", algo_used)
    print("Best Path:", best_path)

    # Visualization
    visualize_graph(temp_graph, bfs_path, "BFS Path")
    visualize_graph(temp_graph, dfs_path, "DFS Path")
    visualize_graph(temp_graph, astar_path, "A* Path")
    visualize_graph(temp_graph, best_path, f"AI Agent Path ({algo_used})")

    # Ask if user wants to run again
    again = input("\nDo you want to run again? (y/n): ").strip().lower()
    if again != 'y':
        print("Exiting program. Goodbye! 👋")
        break
