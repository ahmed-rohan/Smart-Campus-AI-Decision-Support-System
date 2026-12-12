Smart Campus AI Decision Support and Automation System
======================================================

How to Run in VS Code:
1. Unzip this folder and open the 'smart_campus_project' folder in VS Code.
2. No external libraries are needed (uses Python 3 standard library only).
3. Open 'main.py' and click the Run button (or run 'python main.py' in the VS Code terminal).
4. Enter all request inputs step-by-step in the terminal when prompted.

Project Files:
- preprocessing.py    : Input validation, normalization, and 7-feature ANN vector
- ann_priority.py     : Perceptron (binary baseline) + MLP (7-4-3-4 multiclass priority)
- logic_kb.py         : First-Order Logic (FOL) facts, rules R1-R4, forward chaining gatekeeper
- csp_scheduler.py    : Backtracking CSP solver for G1-G6 with clash and precedence constraints
- search_navigation.py: 13-node Campus Graph with BFS (unweighted), A* (weighted), and UCS (fallback)
- router.py           : Request Router and Final Response Layer
- main.py             : Interactive user-input entry point
