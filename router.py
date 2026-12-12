# Module 6 & 7: Request Router + Final Response Layer
# Routes each request type through ONLY the required AI modules
# and combines all outputs into one clear final response.

from preprocessing import preprocess_request
from ann_priority import predict_priority
from logic_kb import validate_request
from csp_scheduler import schedule_resource
from search_navigation import find_campus_route


def route_and_process(raw_request):
    """
    Main platform pipeline controller.
    1. Runs Input & Preprocessing.
    2. Routes the request based on request_type:
       - Navigation_Only        -> Search
       - Eligibility_Check      -> Logic / KB
       - Booking_or_Scheduling  -> Logic / KB -> CSP -> (optional Search)
       - Urgent_Service_Request -> ANN -> Logic / KB -> CSP -> (optional Search)
       - Full_Service_Request   -> ANN -> Logic / KB -> CSP -> Search
    3. Builds and returns the final response dictionary.
    """
    # Step 1: Preprocessing
    request = preprocess_request(raw_request)
    req_type = request["request_type"]

    response = {
        "user": request["user_name"],
        "role": request["role"],
        "request_type": req_type,
        "modules_used": ["Input & Preprocessing", "Request Router"],
        "priority_result": None,
        "logic_result": None,
        "csp_result": None,
        "route_result": None,
        "status": "Approved",
        "summary": "",
    }

    # Pipeline 1: Navigation_Only -> Search directly
    if req_type == "Navigation_Only":
        response["modules_used"].append("Search & Navigation")
        response["route_result"] = find_campus_route(
            request["start_location"],
            request["destination"],
            weighted=request["weighted"],
            use_heuristic=request["use_heuristic"],
        )
        response["summary"] = "Route computed successfully."
        return response

    # Pipeline 2: Eligibility_Check -> Logic / KB only
    if req_type == "Eligibility_Check":
        response["modules_used"].append("Logic / KB")
        logic_res = validate_request(request)
        response["logic_result"] = logic_res
        response["status"] = "Eligible / Approved" if logic_res["allowed"] else "Rejected"
        response["summary"] = logic_res["reason"]
        return response

    # Step 2 (for Urgent_Service_Request & Full_Service_Request): ANN Priority
    priority_label = "Normal"
    if req_type in ["Urgent_Service_Request", "Full_Service_Request"]:
        response["modules_used"].append("ANN Priority")
        ann_res = predict_priority(request["ann_features"])
        response["priority_result"] = ann_res
        priority_label = ann_res["mlp_priority"]

    # Step 3: Logic / KB Gatekeeper (runs BEFORE CSP)
    response["modules_used"].append("Logic / KB")
    logic_res = validate_request(request)
    response["logic_result"] = logic_res

    if not logic_res["allowed"]:
        response["status"] = "Rejected"
        response["summary"] = (
            "Stopped at Logic / KB gatekeeper: " + logic_res["reason"]
        )
        return response

    # Step 4: CSP Scheduler (only after Logic / KB approves)
    response["modules_used"].append("CSP Scheduler")
    csp_res = schedule_resource(
        group_id=request["group_id"],
        priority=priority_label,
    )
    response["csp_result"] = csp_res

    if not csp_res["assigned"]:
        response["status"] = "Failed"
        response["summary"] = csp_res["reason"]
        return response

    # Step 5: Search & Navigation (always for Full_Service_Request, or if route requested)
    if req_type == "Full_Service_Request" or request["need_route"]:
        start_loc = request["start_location"]
        dest_loc = request["destination"] if request["destination"] else csp_res["assigned_room"]
        response["modules_used"].append("Search & Navigation")
        response["route_result"] = find_campus_route(
            start_loc,
            dest_loc,
            weighted=request["weighted"],
            use_heuristic=request["use_heuristic"],
        )

    response["status"] = "Completed"
    response["summary"] = (
        f"Request approved and assigned {csp_res['assigned_room']} "
        f"at {csp_res['slot_time']}."
    )
    return response


def format_final_response(response):
    """
    Formats the final response dictionary into a clean, readable report
    to display to the user in the terminal.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("SMART CAMPUS AI - FINAL RESPONSE")
    lines.append("=" * 60)
    lines.append(f"User         : {response['user']} ({response['role']})")
    lines.append(f"Request Type : {response['request_type']}")
    lines.append(f"Pipeline Used: {' -> '.join(response['modules_used'])}")
    lines.append(f"Final Status : {response['status']}")

    if response["priority_result"]:
        p = response["priority_result"]
        lines.append("-" * 60)
        lines.append("[ANN Priority Module]")
        lines.append(f"  Perceptron (Binary) : {p['perceptron_urgent']}")
        lines.append(f"  MLP (Multiclass)    : {p['mlp_priority']} (confidence: {p['confidence']})")

    if response["logic_result"]:
        lg = response["logic_result"]
        lines.append("-" * 60)
        lines.append("[Logic / Knowledge Base Module]")
        lines.append(f"  Allowed : {lg['allowed']}")
        lines.append(f"  Reason  : {lg['reason']}")

    if response["csp_result"]:
        c = response["csp_result"]
        lines.append("-" * 60)
        lines.append("[CSP Scheduler Module]")
        if c["assigned"]:
            lines.append(f"  Group Assigned : {c['group_id']}")
            lines.append(f"  Room Assigned  : {c['assigned_room']}")
            lines.append(f"  Time Slot      : {c['slot_time']}")
            lines.append(f"  All Slots (G1-G6): {c['full_schedule']}")
        else:
            lines.append(f"  Error: {c['reason']}")

    if response["route_result"]:
        r = response["route_result"]
        lines.append("-" * 60)
        lines.append("[Search & Navigation Module]")
        lines.append(f"  Algorithm : {r['algorithm']}")
        lines.append(f"  Route     : {' -> '.join(r['path'])}")
        lines.append(f"  Total Cost: {r['cost']}")

    lines.append("-" * 60)
    lines.append(f"Explanation  : {response['summary']}")
    lines.append("=" * 60)
    return "\n".join(lines)
