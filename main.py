# Main Runner for Smart Campus AI Decision Support and Automation System
# Open this folder in VS Code and run: python main.py
# All request data is entered interactively by the user.

from router import route_and_process, format_final_response
from search_navigation import CAMPUS_GRAPH
from preprocessing import VALID_ROLES, VALID_REQUEST_TYPES
from csp_scheduler import GROUPS

# Users already defined in the project PDF FOL diagram
KNOWN_KB_USERS = {"Ali", "Sara", "DrKhan"}


def get_non_empty_text(prompt_text):
    """
    Repeatedly asks the user for text input until a non-empty value is entered.
    """
    while True:
        value = input(prompt_text).strip()
        if value:
            return value
        print("Input cannot be empty. Please try again.")


def get_yes_no(prompt_text):
    """
    Safely reads a yes/no ('y' or 'n') answer from the user.
    Returns True for 'y' and False for 'n'.
    """
    while True:
        answer = input(prompt_text).strip().lower()
        if answer in ["y", "yes"]:
            return True
        if answer in ["n", "no"]:
            return False
        print("Invalid input. Please enter 'y' or 'n'.")


def get_valid_choice(prompt_text, options):
    """
    Displays numbered options to the user and safely reads a valid choice
    without crashing on wrong numbers or text input.
    """
    for index, option in enumerate(options, start=1):
        print(f"  {index}. {option}")

    while True:
        try:
            choice = int(input(prompt_text))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            print(f"Please enter a number between 1 and {len(options)}.")
        except ValueError:
            print("Invalid input. Please enter a number.")


def get_valid_number(prompt_text, min_val, max_val):
    """
    Safely reads a numeric value within [min_val, max_val] using try/except.
    """
    while True:
        try:
            value = float(input(prompt_text))
            if min_val <= value <= max_val:
                return value
            print(f"Please enter a number between {min_val} and {max_val}.")
        except ValueError:
            print("Invalid input. Please enter a valid number.")


def collect_user_facts(user_name, role):
    """
    If the entered user is not already in the PDF Knowledge Base
    (Ali, Sara, DrKhan), asks the user for their FOL facts so the
    Logic / KB rules (R1-R4) can evaluate them accurately.
    """
    extra_facts = []
    if user_name in KNOWN_KB_USERS:
        return extra_facts

    if role == "Student":
        extra_facts.append(("Student", user_name, None))
        if get_yes_no("Has this student completed ProgrammingFundamentals? (y/n): "):
            extra_facts.append(("Completed", user_name, "ProgrammingFundamentals"))
        if get_yes_no("Is this student enrolled in AI? (y/n): "):
            extra_facts.append(("Enrolled", user_name, "AI"))
    elif role == "Instructor":
        if get_yes_no("Does this instructor teach AI? (y/n): "):
            extra_facts.append(("Teaches", user_name, "AI"))

    return extra_facts


def collect_search_options(raw_request, ask_destination=True):
    """
    Asks the user for start location, optional destination, and search mode
    (A*, UCS, or BFS) using the predefined campus locations.
    """
    locations = list(CAMPUS_GRAPH.keys())

    print("\nSelect Start Location:")
    raw_request["start_location"] = get_valid_choice("Start number: ", locations)

    if ask_destination:
        print("\nSelect Destination:")
        raw_request["destination"] = get_valid_choice("Destination number: ", locations)

    print("\nSelect Search Mode:")
    mode = get_valid_choice(
        "Search mode number: ",
        ["A* (Weighted + Heuristic)", "UCS (Weighted Fallback)", "BFS (Unweighted)"],
    )
    raw_request["weighted"] = mode != "BFS (Unweighted)"
    raw_request["use_heuristic"] = mode == "A* (Weighted + Heuristic)"


def collect_and_run_request():
    """
    Asks the user for every required input field for their chosen request type,
    runs the AI routing pipeline, and prints the final formatted response.
    """
    print("\n=== Submit a Smart Campus Request ===")
    user_name = get_non_empty_text("Enter user name (e.g., Ali, Sara, DrKhan, or any name): ")

    print("\nSelect Role:")
    role = get_valid_choice("Role number: ", VALID_ROLES)

    print("\nSelect Request Type:")
    request_type = get_valid_choice("Request type number: ", VALID_REQUEST_TYPES)

    raw_request = {
        "user_name": user_name,
        "role": role,
        "request_type": request_type,
    }

    if request_type == "Navigation_Only":
        collect_search_options(raw_request, ask_destination=True)

    elif request_type == "Eligibility_Check":
        raw_request["course"] = get_non_empty_text("Enter course name (e.g., AI): ")
        raw_request["extra_facts"] = collect_user_facts(user_name, role)

    else:
        raw_request["resource"] = get_non_empty_text("Enter resource/lab name (e.g., Lab1): ")
        raw_request["extra_facts"] = collect_user_facts(user_name, role)

        print("\nSelect Group ID for CSP Scheduling:")
        raw_request["group_id"] = get_valid_choice("Group number: ", GROUPS)

        if request_type in ["Urgent_Service_Request", "Full_Service_Request"]:
            print("\nEnter ANN Priority Inputs:")
            raw_request["severity"] = get_valid_number("Severity (1-5): ", 1, 5)
            raw_request["time_sensitivity"] = get_valid_number("Time Sensitivity (1-5): ", 1, 5)
            raw_request["crowd_level"] = get_valid_number("Crowd Level (1-5): ", 1, 5)
            raw_request["distance"] = get_valid_number("Distance score (1-10): ", 1, 10)
            raw_request["eligible_flag"] = get_yes_no("Is user eligible? (y/n): ")

        if request_type == "Full_Service_Request":
            raw_request["need_route"] = True
            collect_search_options(raw_request, ask_destination=False)
        else:
            raw_request["need_route"] = get_yes_no("Need route guidance after scheduling? (y/n): ")
            if raw_request["need_route"]:
                collect_search_options(raw_request, ask_destination=False)

    try:
        result = route_and_process(raw_request)
        print("\n" + format_final_response(result))
    except Exception as err:
        print(f"\nError processing request: {err}")


def main():
    """
    Entry point of the Smart Campus AI system. Repeatedly collects user
    requests until the user chooses to exit.
    """
    print("Welcome to the Smart Campus AI Decision Support System!")
    while True:
        collect_and_run_request()
        if not get_yes_no("\nDo you want to submit another request? (y/n): "):
            print("Exiting Smart Campus AI System. Goodbye!")
            break


if __name__ == "__main__":
    main()
