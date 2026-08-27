import numpy as np


def normalize(value, minimum, maximum):
    """
    Normalize a value into the range 0-1.
    """

    if maximum <= minimum:
        return 0.0

    score = (
        value - minimum
    ) / (
        maximum - minimum
    )

    return float(
        np.clip(
            score,
            0,
            1,
        )
    )


def calculate_rule_scores(record: dict):
    """
    Calculate rule-based support for each known failure mode.

    These rules are not the final diagnosis.
    They provide additional physical/operational evidence
    to the RootCause Engine.
    """

    air_temp = float(
        record["Air temperature [K]"]
    )

    process_temp = float(
        record["Process temperature [K]"]
    )

    rpm = float(
        record["Rotational speed [rpm]"]
    )

    torque = float(
        record["Torque [Nm]"]
    )

    tool_wear = float(
        record["Tool wear [min]"]
    )

    temperature_difference = (
        process_temp - air_temp
    )

    power_kw = (
        torque
        * (
            2
            * np.pi
            * rpm
            / 60
        )
        / 1000
    )

    scores = {}

    evidence = {}

    # ---------------------------------------------------------
    # TWF — Tool Wear Failure
    # ---------------------------------------------------------

    twf_score = normalize(
        tool_wear,
        180,
        250,
    )

    scores["TWF"] = twf_score

    evidence["TWF"] = [
        (
            f"Tool wear is {tool_wear:.1f} minutes."
        )
    ]

    # ---------------------------------------------------------
    # HDF — Heat Dissipation Failure
    #
    # HDF risk increases when:
    # temperature difference is small
    # and rotational speed is relatively low.
    # ---------------------------------------------------------

    low_temp_difference = (
        1
        - normalize(
            temperature_difference,
            7,
            12,
        )
    )

    low_rpm = (
        1
        - normalize(
            rpm,
            1200,
            1700,
        )
    )

    hdf_score = (
        0.60
        * low_temp_difference
        +
        0.40
        * low_rpm
    )

    scores["HDF"] = float(
        np.clip(
            hdf_score,
            0,
            1,
        )
    )

    evidence["HDF"] = [
        (
            f"Temperature difference is "
            f"{temperature_difference:.2f} K."
        ),
        (
            f"Rotational speed is "
            f"{rpm:.0f} rpm."
        ),
    ]

    # ---------------------------------------------------------
    # PWF — Power Failure
    #
    # Extremely low or high mechanical power may indicate
    # abnormal power conditions.
    # ---------------------------------------------------------

    low_power = (
        1
        - normalize(
            power_kw,
            3.5,
            5.0,
        )
    )

    high_power = normalize(
        power_kw,
        8.0,
        10.5,
    )

    pwf_score = max(
        low_power,
        high_power,
    )

    scores["PWF"] = float(
        np.clip(
            pwf_score,
            0,
            1,
        )
    )

    evidence["PWF"] = [
        (
            f"Estimated mechanical power is "
            f"{power_kw:.2f} kW."
        ),
        (
            f"Torque is {torque:.2f} Nm at "
            f"{rpm:.0f} rpm."
        ),
    ]

    # ---------------------------------------------------------
    # OSF — Overstrain Failure
    #
    # Increased torque combined with tool wear
    # provides evidence of mechanical overstrain.
    # ---------------------------------------------------------

    torque_score = normalize(
        torque,
        45,
        70,
    )

    wear_score = normalize(
        tool_wear,
        120,
        250,
    )

    interaction_score = (
        torque_score
        * wear_score
    )

    osf_score = (
        0.45
        * torque_score
        +
        0.35
        * wear_score
        +
        0.20
        * interaction_score
    )

    scores["OSF"] = float(
        np.clip(
            osf_score,
            0,
            1,
        )
    )

    evidence["OSF"] = [
        (
            f"Torque is {torque:.2f} Nm."
        ),
        (
            f"Tool wear is {tool_wear:.1f} minutes."
        ),
    ]

    # ---------------------------------------------------------
    # RNF — Random Failure
    #
    # We intentionally keep RNF low unless deterministic
    # failure modes are weak.
    # ---------------------------------------------------------

    deterministic_max = max(
        scores["TWF"],
        scores["HDF"],
        scores["PWF"],
        scores["OSF"],
    )

    scores["RNF"] = float(
        np.clip(
            0.30
            * (
                1 - deterministic_max
            ),
            0,
            0.30,
        )
    )

    evidence["RNF"] = [
        (
            "No strong deterministic operational "
            "failure pattern was identified."
        )
    ]

    return {
        "scores": scores,
        "evidence": evidence,
        "derived": {
            "temperature_difference": round(
                temperature_difference,
                4,
            ),
            "power_kw": round(
                power_kw,
                4,
            ),
        },
    }