# Module 1: Input & Preprocessing
# Cleans, validates, and standardizes user requests before routing.

VALID_ROLES = ["Student", "Instructor", "Staff"]

VALID_REQUEST_TYPES = [
    "Navigation_Only",
    "Eligibility_Check",
    "Booking_or_Scheduling",
    "Urgent_Service_Request",
    "Full_Service_Request",
]

ROLE_SCORES = {
    "Student": 0.3,
    "Staff": 0.6,
    "Instructor": 1.0,
}

REQUEST_TYPE_SCORES = {
    "Navigation_Only": 0.2,
    "Eligibility_Check": 0.4,
    "Booking_or_Scheduling": 0.6,
    "Full_Service_Request": 0.8,
    "Urgent_Service_Request": 1.0,
}


def normalize_text(text):
    """
    Removes extra spaces from text and returns a clean string.
    If the input is None, returns an empty string.
    """
    if text is None:
        return ""
    return str(text).strip()


def normalize_scale(value, min_val=1, max_val=5, field_name="value"):
    """
    Converts a user-entered numeric rating (like 1 to 5) into a 0.0 to 1.0
    value for the ANN feature vector. Raises ValueError if missing or out of range.
    """
    if value is None or value == "":
        raise ValueError(f"Missing required numeric field: {field_name}.")

    try:
        num = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"Field '{field_name}' must be a valid number.")

    if num < min_val or num > max_val:
        raise ValueError(f"Field '{field_name}' must be between {min_val} and {max_val}.")

    return round((num - min_val) / (max_val - min_val), 3)


def preprocess_request(raw_request):
    """
    Validates all required fields entered by the user, normalizes values,
    and builds the standard request dictionary. Also prepares the 7-input
    ANN feature vector when the request type requires priority prediction.
    """
    if not isinstance(raw_request, dict):
        raise ValueError("Request must be provided as a dictionary.")

    # Required base fields
    user_name = normalize_text(raw_request.get("user_name"))
    role = normalize_text(raw_request.get("role")).title()
    request_type = normalize_text(raw_request.get("request_type"))

    if not user_name:
        raise ValueError("Missing required field: user_name.")

    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Choose from: {VALID_ROLES}")

    if request_type not in VALID_REQUEST_TYPES:
        raise ValueError(
            f"Invalid request_type '{request_type}'. Choose from: {VALID_REQUEST_TYPES}"
        )

    # Build the standard cleaned request object from user inputs
    clean_request = {
        "user_name": user_name,
        "role": role,
        "request_type": request_type,
        "course": normalize_text(raw_request.get("course")),
        "resource": normalize_text(raw_request.get("resource")),
        "group_id": normalize_text(raw_request.get("group_id")).upper(),
        "start_location": normalize_text(raw_request.get("start_location")),
        "destination": normalize_text(raw_request.get("destination")),
        "weighted": bool(raw_request.get("weighted")),
        "use_heuristic": bool(raw_request.get("use_heuristic")),
        "need_route": bool(raw_request.get("need_route")),
        "extra_facts": raw_request.get("extra_facts", []),
        "ann_features": None,
    }

    # Validate required fields for each request type
    if request_type == "Navigation_Only":
        if not clean_request["start_location"] or not clean_request["destination"]:
            raise ValueError(
                "Navigation_Only requires both 'start_location' and 'destination'."
            )

    if request_type == "Eligibility_Check":
        if not clean_request["course"]:
            raise ValueError("Eligibility_Check requires 'course'.")

    if request_type in [
        "Booking_or_Scheduling",
        "Urgent_Service_Request",
        "Full_Service_Request",
    ]:
        if not clean_request["resource"]:
            raise ValueError(f"{request_type} requires 'resource'.")
        if not clean_request["group_id"]:
            raise ValueError(f"{request_type} requires 'group_id'.")

    if request_type == "Full_Service_Request" or clean_request["need_route"]:
        if not clean_request["start_location"]:
            raise ValueError("Route guidance requires 'start_location'.")

    # Prepare the 7-feature ANN vector in fixed order:
    # [x1 Role, x2 RequestType, x3 Severity, x4 TimeSensitivity,
    #  x5 CrowdLevel, x6 Distance, x7 Eligibility]
    if request_type in ["Urgent_Service_Request", "Full_Service_Request"]:
        severity = normalize_scale(raw_request.get("severity"), 1, 5, "severity")
        time_sens = normalize_scale(
            raw_request.get("time_sensitivity"), 1, 5, "time_sensitivity"
        )
        crowd = normalize_scale(raw_request.get("crowd_level"), 1, 5, "crowd_level")
        distance = normalize_scale(raw_request.get("distance"), 1, 10, "distance")
        eligibility_flag = 1.0 if raw_request.get("eligible_flag") else 0.0

        clean_request["ann_features"] = [
            ROLE_SCORES[role],
            REQUEST_TYPE_SCORES[request_type],
            severity,
            time_sens,
            crowd,
            distance,
            eligibility_flag,
        ]

    return clean_request
