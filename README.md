# Smart Campus AI Decision Support System

A command-line prototype that combines several AI techniques to process campus
service requests. Depending on the request, it can check eligibility and access,
schedule a resource, estimate request priority, and find a route across a
predefined campus map.

## Requirements

- Python 3
- No third-party packages; the project uses only the Python standard library.

## Run

Open a terminal in the project directory and run:

```powershell
python main.py
```

Follow the prompts to enter a user, role, request type, and any request-specific
details. The program can process multiple requests in one session; answer `n`
when asked whether to submit another request to exit.

## Request types

- **Navigation_Only** — finds a route between two campus locations.
- **Eligibility_Check** — checks course eligibility or instructor authorization
  using the knowledge base.
- **Booking_or_Scheduling** — checks resource access, then schedules a group and
  optionally provides directions.
- **Urgent_Service_Request** — predicts priority, checks authorization, schedules
  a group, and optionally provides directions.
- **Full_Service_Request** — predicts priority, checks authorization, schedules
  a group, and provides directions.

## Processing pipeline

1. **Input & preprocessing** validates request fields and prepares a normalized
   feature vector for priority prediction when needed.
2. **ANN priority** runs a perceptron baseline and a small multilayer perceptron
   for urgent and service requests. Priority prediction does not grant access.
3. **Logic / knowledge base** applies forward-chaining rules to determine
   eligibility and resource authorization. Requests that fail this check do not
   proceed to scheduling.
4. **CSP scheduler** uses backtracking to assign time slots to groups `G1`–`G6`,
   respecting conflict and precedence constraints.
5. **Search & navigation** finds routes over the built-in 13-location campus
   graph using BFS for unweighted routes, A* for weighted routes with a
   heuristic, or UCS for weighted routes without a heuristic.
6. **Request router** selects the modules required for the request and formats
   the final result.

The knowledge base contains example facts for `Ali`, `Sara`, and `DrKhan`.
For other names, the interactive program asks for relevant facts where
applicable. The campus graph, rooms, groups, time slots, and example ANN training
data are defined in the Python modules and can be adapted for a different
campus.

## Project files

| File | Purpose |
| --- | --- |
| `main.py` | Interactive command-line entry point |
| `preprocessing.py` | Input validation, normalization, and ANN feature preparation |
| `ann_priority.py` | Perceptron baseline and multiclass MLP priority prediction |
| `logic_kb.py` | Knowledge-base facts, inference rules, and authorization checks |
| `csp_scheduler.py` | Backtracking scheduler for groups, rooms, and time slots |
| `search_navigation.py` | Campus graph and BFS, A*, and UCS route search |
| `router.py` | Request pipeline orchestration and response formatting |

## Notes

This is an educational prototype with predefined campus data and a small
in-module training dataset. It is not connected to live campus systems, and its
predictions and authorization facts should not be treated as production
decisions.
