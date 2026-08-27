SCENARIOS = {

    "cooling": {
        "name": "Cooling System Failure",

        "failure_code": "HDF",

        "description": (
            "Simulates degraded heat-dissipation "
            "and cooling conditions."
        ),

        "deterministic": True,
    },

    "tool_wear": {
        "name": "Tool Wear Failure",

        "failure_code": "TWF",

        "description": (
            "Simulates excessive tool degradation "
            "and wear conditions."
        ),

        "deterministic": True,
    },

    "power": {
        "name": "Power System Failure",

        "failure_code": "PWF",

        "description": (
            "Simulates abnormal rotational speed, "
            "torque and power-demand conditions."
        ),

        "deterministic": True,
    },

    "overstrain": {
        "name": "Mechanical Overstrain",

        "failure_code": "OSF",

        "description": (
            "Simulates excessive mechanical loading "
            "and overstrain conditions."
        ),

        "deterministic": True,
    },

    "random": {
        "name": "Unclassified Failure Scenario",

        "failure_code": "RNF",

        "description": (
            "Generates an unusual operating condition "
            "that may not match any deterministic "
            "failure class."
        ),

        "deterministic": False,
    },
}