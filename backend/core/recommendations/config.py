RECOMMENDATION_LIBRARY = {

    "TWF": {
        "severity": "high",

        "actions": [
            {
                "priority": "high",
                "action":
                    "Inspect the cutting or tooling component "
                    "for excessive wear.",

                "reason":
                    "The diagnostic system identified tool "
                    "wear or tool degradation as the leading "
                    "failure mechanism.",

                "expected_impact":
                    "Reduces the probability of progressive "
                    "tool damage and poor machining quality.",
            },

            {
                "priority": "medium",
                "action":
                    "Replace the tool if wear exceeds the "
                    "acceptable maintenance threshold.",

                "reason":
                    "Continued operation with excessive tool "
                    "wear can increase mechanical loading.",

                "expected_impact":
                    "Restores normal operating conditions and "
                    "reduces secondary equipment stress.",
            },

            {
                "priority": "low",
                "action":
                    "Review the preventive tool replacement "
                    "schedule.",

                "reason":
                    "Recurring tool-wear incidents may indicate "
                    "that maintenance intervals are too long.",

                "expected_impact":
                    "Improves preventive maintenance planning.",
            },
        ],
    },

    "HDF": {
        "severity": "critical",

        "actions": [
            {
                "priority": "critical",
                "action":
                    "Inspect the cooling and heat-dissipation "
                    "system immediately.",

                "reason":
                    "The detected operating pattern is "
                    "consistent with inadequate heat "
                    "dissipation.",

                "expected_impact":
                    "Prevents thermal damage and further "
                    "temperature escalation.",
            },

            {
                "priority": "high",
                "action":
                    "Verify airflow, coolant circulation and "
                    "temperature-control components.",

                "reason":
                    "Restricted cooling can create abnormal "
                    "temperature differences during operation.",

                "expected_impact":
                    "Restores effective thermal regulation.",
            },

            {
                "priority": "medium",
                "action":
                    "Review recent process-temperature trends.",

                "reason":
                    "Temperature history can reveal gradual "
                    "cooling-system degradation.",

                "expected_impact":
                    "Supports earlier detection of future "
                    "thermal failures.",
            },
        ],
    },

    "PWF": {
        "severity": "critical",

        "actions": [
            {
                "priority": "critical",
                "action":
                    "Inspect power-demand conditions before "
                    "continuing normal operation.",

                "reason":
                    "The diagnosed operating state is "
                    "consistent with abnormal power behaviour.",

                "expected_impact":
                    "Reduces the risk of equipment damage from "
                    "unsafe operating power.",
            },

            {
                "priority": "high",
                "action":
                    "Verify rotational speed and torque "
                    "conditions.",

                "reason":
                    "Power behaviour depends strongly on the "
                    "interaction between rotational speed "
                    "and torque.",

                "expected_impact":
                    "Identifies whether abnormal mechanical "
                    "loading is driving the power condition.",
            },

            {
                "priority": "medium",
                "action":
                    "Review operating setpoints and machine "
                    "load requirements.",

                "reason":
                    "Incorrect operating setpoints can create "
                    "abnormal power demand.",

                "expected_impact":
                    "Helps return the machine to its expected "
                    "operating envelope.",
            },
        ],
    },

    "OSF": {
        "severity": "critical",

        "actions": [
            {
                "priority": "critical",
                "action":
                    "Reduce machine load and inspect the "
                    "mechanical system for overstrain.",

                "reason":
                    "The diagnosed pattern indicates excessive "
                    "mechanical loading.",

                "expected_impact":
                    "Reduces the chance of structural or "
                    "mechanical component damage.",
            },

            {
                "priority": "high",
                "action":
                    "Inspect torque and tool-wear conditions.",

                "reason":
                    "High torque combined with tool wear can "
                    "increase mechanical stress.",

                "expected_impact":
                    "Identifies the operating factors "
                    "contributing to excessive strain.",
            },

            {
                "priority": "medium",
                "action":
                    "Review machine loading limits and "
                    "operating procedures.",

                "reason":
                    "Repeated operation near mechanical limits "
                    "can accelerate component degradation.",

                "expected_impact":
                    "Reduces recurrence of overstrain events.",
            },
        ],
    },

    "RNF": {
        "severity": "medium",

        "actions": [
            {
                "priority": "high",
                "action":
                    "Escalate the incident for manual "
                    "engineering inspection.",

                "reason":
                    "The failure could not be associated "
                    "strongly with a known deterministic "
                    "failure mechanism.",

                "expected_impact":
                    "Allows investigation of conditions not "
                    "represented by the current diagnostic "
                    "knowledge base.",
            },

            {
                "priority": "medium",
                "action":
                    "Capture and preserve the complete machine "
                    "state for further analysis.",

                "reason":
                    "Unclassified failures require additional "
                    "operational evidence.",

                "expected_impact":
                    "Improves future diagnosis and historical "
                    "pattern matching.",
            },
        ],
    },
}


SEVERITY_ORDER = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}