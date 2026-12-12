# Module 3: Logic / Knowledge Base Module
# Uses First-Order Logic (FOL) facts and forward-chaining rules (R1 to R4)
# to verify eligibility, lab access, and role authorization.
# Acts as a gatekeeper before CSP scheduling.


def build_knowledge_base(extra_facts=None):
    """
    Creates the campus Knowledge Base from the project FOL diagram facts
    plus any user-provided facts entered at runtime.
    Each fact is stored as a tuple: (Predicate, Arg1, Arg2).
    """
    facts = {
        ("Teaches", "DrKhan", "AI"),
        ("Enrolled", "Ali", "AI"),
        ("Student", "Sara", None),
        ("Student", "Ali", None),
        ("Completed", "Ali", "ProgrammingFundamentals"),
    }
    if extra_facts:
        facts.update(extra_facts)
    return facts


def apply_forward_chaining(facts):
    """
    Applies the four FOL rules (R1, R2, R3, R4) repeatedly until no new
    facts can be derived. Returns the updated facts set and a list of
    explanations for derived facts.
    """
    derived_steps = []
    changed = True

    while changed:
        changed = False
        new_facts = set()

        for predicate, arg1, arg2 in facts:
            # R1: Teaches(x, AI) => Instructor(x, AI)
            if predicate == "Teaches" and arg2 == "AI":
                inferred = ("Instructor", arg1, "AI")
                if inferred not in facts:
                    new_facts.add(inferred)
                    derived_steps.append(f"R1: Teaches({arg1}, AI) => Instructor({arg1}, AI)")

            # R2: Student(x) & Completed(x, ProgrammingFundamentals) => Eligible(x, AI)
            if predicate == "Student":
                if ("Completed", arg1, "ProgrammingFundamentals") in facts:
                    inferred = ("Eligible", arg1, "AI")
                    if inferred not in facts:
                        new_facts.add(inferred)
                        derived_steps.append(
                            f"R2: Student({arg1}) & Completed({arg1}, ProgrammingFundamentals) => Eligible({arg1}, AI)"
                        )

            # R3: Enrolled(x, AI) => UsesLab(x, Lab1)
            if predicate == "Enrolled" and arg2 == "AI":
                inferred = ("UsesLab", arg1, "Lab1")
                if inferred not in facts:
                    new_facts.add(inferred)
                    derived_steps.append(f"R3: Enrolled({arg1}, AI) => UsesLab({arg1}, Lab1)")

            # R4: Instructor(x, AI) => UsesLab(x, Lab1)
            if predicate == "Instructor" and arg2 == "AI":
                inferred = ("UsesLab", arg1, "Lab1")
                if inferred not in facts:
                    new_facts.add(inferred)
                    derived_steps.append(f"R4: Instructor({arg1}, AI) => UsesLab({arg1}, Lab1)")

        if new_facts:
            facts.update(new_facts)
            changed = True

    return facts, derived_steps


def validate_request(request):
    """
    Checks whether the user's request is logically allowed based on
    entailed facts in the Knowledge Base. Returns a dictionary with
    allowed status (True/False), explanation, and derived rules used.
    """
    user = request["user_name"]
    role = request["role"]
    req_type = request["request_type"]
    course = request["course"]
    resource = request["resource"]

    facts = build_knowledge_base(request.get("extra_facts"))
    facts, derived_steps = apply_forward_chaining(facts)

    # Check 1: Eligibility_Check request
    if req_type == "Eligibility_Check":
        if ("Eligible", user, course) in facts:
            return {
                "allowed": True,
                "reason": f"{user} is logically eligible for {course}.",
                "derived_steps": derived_steps,
            }
        elif ("Instructor", user, course) in facts:
            return {
                "allowed": True,
                "reason": f"{user} is an authorized instructor for {course}.",
                "derived_steps": derived_steps,
            }
        else:
            return {
                "allowed": False,
                "reason": (
                    f"{user} is NOT eligible for {course} "
                    "(missing required prerequisite or enrollment fact in KB)."
                ),
                "derived_steps": derived_steps,
            }

    # Check 2: Resource / Lab access for Booking, Urgent, or Full Service
    if ("UsesLab", user, resource) in facts:
        return {
            "allowed": True,
            "reason": f"{user} ({role}) is authorized to use {resource}.",
            "derived_steps": derived_steps,
        }

    # Staff are allowed general urgent campus service handling
    if role == "Staff" and req_type == "Urgent_Service_Request":
        return {
            "allowed": True,
            "reason": f"{user} (Staff) is authorized for urgent campus service handling.",
            "derived_steps": derived_steps,
        }

    # Otherwise reject the request at the gatekeeper
    return {
        "allowed": False,
        "reason": (
            f"Access Denied: {user} ({role}) is not authorized for {resource} "
            "according to the Knowledge Base rules."
        ),
        "derived_steps": derived_steps,
    }
