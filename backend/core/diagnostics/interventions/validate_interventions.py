
"""
Sprint 3.1: Independent validation of intervention definitions.

Tests dataset-rule boundaries using controlled synthetic records.
No production data or models are modified.
"""

from backend.core.diagnostics.interventions.intervention_definitions import (
    calculate_mechanical_power_w,
    evaluate_hdf_condition,
    evaluate_pwf_condition,
    evaluate_osf_condition,
    evaluate_twf_wear_state,
)


def make_record(
    air=300.0,
    process=310.0,
    rpm=1500.0,
    torque=30.0,
    wear=100.0,
    product_type="L",
):
    return {
        "Air temperature [K]": air,
        "Process temperature [K]": process,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
        "Type": product_type,
    }


def check(name, condition):
    if not condition:
        raise AssertionError(f"FAILED: {name}")

    print(f"PASS: {name}")


def main():
    print("\nSPRINT 3.1: FAILURE DEFINITION VALIDATION")
    print("-----------------------------------------")

    # -----------------------------------------------------
    # 1. HDF
    # -----------------------------------------------------

    hdf_record = make_record(
        air=300.0,
        process=308.5,
        rpm=1379.0,
    )

    check(
        "HDF activates below both thresholds",
        evaluate_hdf_condition(hdf_record),
    )

    hdf_boundary_temperature = make_record(
        air=300.0,
        process=308.6,
        rpm=1379.0,
    )

    check(
        "HDF does not activate at differential boundary",
        not evaluate_hdf_condition(
            hdf_boundary_temperature
        ),
    )

    hdf_boundary_speed = make_record(
        air=300.0,
        process=308.5,
        rpm=1380.0,
    )

    check(
        "HDF does not activate at speed boundary",
        not evaluate_hdf_condition(
            hdf_boundary_speed
        ),
    )

    # -----------------------------------------------------
    # 2. PWF
    # -----------------------------------------------------

    low_power = make_record(
        rpm=1000.0,
        torque=20.0,
    )

    normal_power = make_record(
        rpm=1500.0,
        torque=30.0,
    )

    high_power = make_record(
        rpm=3000.0,
        torque=30.0,
    )

    check(
        "PWF detects low mechanical power",
        evaluate_pwf_condition(low_power),
    )

    check(
        "PWF accepts power inside permitted envelope",
        not evaluate_pwf_condition(normal_power),
    )

    check(
        "PWF detects high mechanical power",
        evaluate_pwf_condition(high_power),
    )

    # -----------------------------------------------------
    # 3. OSF
    # -----------------------------------------------------

    check(
        "OSF detects Type L threshold exceedance",
        evaluate_osf_condition(
            make_record(
                wear=200.0,
                torque=56.0,
                product_type="L",
            )
        ),
    )

    check(
        "OSF detects Type M threshold exceedance",
        evaluate_osf_condition(
            make_record(
                wear=200.0,
                torque=61.0,
                product_type="M",
            )
        ),
    )

    check(
        "OSF detects Type H threshold exceedance",
        evaluate_osf_condition(
            make_record(
                wear=200.0,
                torque=66.0,
                product_type="H",
            )
        ),
    )

    check(
        "OSF does not activate at exact Type M threshold",
        not evaluate_osf_condition(
            make_record(
                wear=200.0,
                torque=60.0,
                product_type="M",
            )
        ),
    )

    # -----------------------------------------------------
    # 4. TWF wear-state indicator
    # -----------------------------------------------------

    check(
        "TWF wear indicator is false below 200 minutes",
        not evaluate_twf_wear_state(
            make_record(wear=199.0)
        ),
    )

    check(
        "TWF wear indicator activates at 200 minutes",
        evaluate_twf_wear_state(
            make_record(wear=200.0)
        ),
    )

    # -----------------------------------------------------
    # 5. Mechanical power calculation
    # -----------------------------------------------------

    calculated_power = calculate_mechanical_power_w(
        rotational_speed_rpm=1500.0,
        torque_nm=30.0,
    )

    expected_power = (
        30.0 * 2.0 * 3.141592653589793 * 1500.0 / 60.0
    )

    check(
        "Mechanical power calculation is consistent",
        abs(calculated_power - expected_power) < 1e-9,
    )

    # -----------------------------------------------------
    # 6. Invalid product type
    # -----------------------------------------------------

    invalid_type_rejected = False

    try:
        evaluate_osf_condition(
            make_record(product_type="X")
        )
    except ValueError:
        invalid_type_rejected = True

    check(
        "Invalid product type is rejected",
        invalid_type_rejected,
    )

    print("\n-----------------------------------------")
    print("ALL FAILURE DEFINITION TESTS PASSED")


if __name__ == "__main__":
    main()
