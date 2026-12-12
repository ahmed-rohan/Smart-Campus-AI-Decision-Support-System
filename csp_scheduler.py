# Module 4: CSP Scheduler
# Assigns conflict-free time slots and campus rooms for groups G1 to G6
# using Backtracking Search and the exact constraints from the project diagram.

GROUPS = ["G1", "G2", "G3", "G4", "G5", "G6"]

# Domain of available time slots (1 to 4)
TIME_SLOTS = {
    1: "Slot 1 (09:00 AM - 10:30 AM)",
    2: "Slot 2 (10:30 AM - 12:00 PM)",
    3: "Slot 3 (12:00 PM - 01:30 PM)",
    4: "Slot 4 (02:00 PM - 03:30 PM)",
}

# Campus rooms mapped to each group/resource
GROUP_ROOMS = {
    "G1": "AI_Lab",
    "G2": "AI_Lab",
    "G3": "Seminar_Room",
    "G4": "Exam_Hall",
    "G5": "Science_Block",
    "G6": "Library",
}

# Exact inequality constraints from the CSP diagram
NOT_EQUAL_CONSTRAINTS = [
    ("G1", "G2"),  # !=
    ("G1", "G3"),  # != examiner clash
    ("G1", "G4"),  # !=
    ("G2", "G4"),  # !=
    ("G2", "G5"),  # != supervisor clash
    ("G3", "G5"),  # !=
    ("G3", "G6"),  # !=
    ("G5", "G6"),  # !=
]


def is_valid_assignment(group, slot, assignment):
    """
    Checks if assigning 'slot' to 'group' respects all CSP diagram constraints:
    - All != constraints (including examiner and supervisor clashes)
    - Precedence constraint: G4 < G3
    """
    # Check all != constraints
    for g_a, g_b in NOT_EQUAL_CONSTRAINTS:
        if group == g_a and g_b in assignment and assignment[g_b] == slot:
            return False
        if group == g_b and g_a in assignment and assignment[g_a] == slot:
            return False

    # Check precedence constraint: G4 < G3
    if group == "G4" and "G3" in assignment:
        if not (slot < assignment["G3"]):
            return False
    if group == "G3" and "G4" in assignment:
        if not (assignment["G4"] < slot):
            return False

    return True


def backtrack(assignment, slot_order):
    """
    Simple recursive backtracking search to assign a valid time slot
    to each group in G1..G6. Returns the complete assignment dictionary
    or None if no valid schedule exists.
    """
    if len(assignment) == len(GROUPS):
        return assignment

    # Pick the next unassigned group
    for group in GROUPS:
        if group not in assignment:
            current_group = group
            break

    # Try each available slot in the domain
    for slot in slot_order:
        if is_valid_assignment(current_group, slot, assignment):
            assignment[current_group] = slot
            result = backtrack(assignment, slot_order)
            if result is not None:
                return result
            del assignment[current_group]  # Backtrack

    return None


def schedule_resource(group_id="G1", priority="Normal"):
    """
    Solves the CSP to get a conflict-free schedule for G1..G6 and returns
    the assigned slot and room for the requested group_id.
    Urgent/High priority requests prefer earlier slots first.
    """
    if group_id not in GROUPS:
        raise ValueError(f"Invalid group_id '{group_id}'. Must be one of {GROUPS}.")

    # Prefer earliest slots first (1, 2, 3, 4); normal/low can also use standard order
    slot_order = [1, 2, 3, 4]
    if priority in ["Low", "Normal"]:
        slot_order = [2, 3, 1, 4]

    schedule = backtrack({}, slot_order)

    if schedule is None:
        return {
            "assigned": False,
            "reason": "No conflict-free schedule could be found.",
        }

    assigned_slot = schedule[group_id]
    assigned_room = GROUP_ROOMS[group_id]

    return {
        "assigned": True,
        "group_id": group_id,
        "slot_number": assigned_slot,
        "slot_time": TIME_SLOTS[assigned_slot],
        "assigned_room": assigned_room,
        "full_schedule": schedule,
    }
