
"""
Sprint 3.2: Controlled Intervention Engine Validation.

Tests all supported interventions, state preservation,
cross-fault effects, input validation and inconclusive cases.
"""

from copy import deepcopy

from backend.core.diagnostics.interventions.intervention_engine import (
    apply_intervention,
    VERIFIED,
    INCONCLUSIVE,
)


passed = 0
failed = 0


def check(description, condition):
    global passed, failed

    if condition:
        passed += 1
        print(f"PASS: {description}")
    else:
        failed += 1
        print(f"FAIL: {description}")


def make_record(
    product_type="L",
    air_temp=300.0,
    process_temp=310.0,
    rpm=1500.0,
    torque=40.0,
    wear=100.0,
):
    return {
        "Type": product_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }


def main():
    global passed, failed

    print("\nSPRINT 3.2: INTERVENTION ENGINE VALIDATION")
    print("=" * 55)

    # --------------------------------------------------
    # 1. HDF intervention
    # --------------------------------------------------

    hdf_record = make_record(
        process_temp=307.0,
        rpm=1300.0,
    )
    original = deepcopy(hdf_record)

    result = apply_intervention(hdf_record, "HDF")

    check(
        "HDF intervention is verified",
        result["outcome"] == VERIFIED,
    )

    check(
        "HDF condition is cleared",
        result["after_conditions"]["HDF"] is False,
    )

    check(
        "HDF thermal differential reaches 8.6 K",
        abs(
            result["modified_state"]["Process temperature [K]"]
            - result["modified_state"]["Air temperature [K]"]
            - 8.6
        ) < 1e-9,
    )

    check(
        "HDF original input remains unchanged",
        hdf_record == original
        and result["original_state_preserved"],
    )

    # --------------------------------------------------
    # 2. PWF intervention
    # --------------------------------------------------

    pwf_record = make_record(
        process_temp=310.0,
        rpm=500.0,
        torque=20.0,
    )
    original = deepcopy(pwf_record)

    result = apply_intervention(pwf_record, "PWF")

    check(
        "PWF intervention is verified",
        result["outcome"] == VERIFIED,
    )

    check(
        "PWF condition is cleared",
        result["after_conditions"]["PWF"] is False,
    )

    check(
        "PWF resulting power is within permitted envelope",
        3500.0 <= result["intervention_details"]["new_power_w"]
        <= 9000.0,
    )

    check(
        "PWF original input remains unchanged",
        pwf_record == original
        and result["original_state_preserved"],
    )

    # --------------------------------------------------
    # 3. OSF intervention
    # --------------------------------------------------

    osf_record = make_record(
        product_type="L",
        rpm=1500.0,
        torque=60.0,
        wear=220.0,
    )
    original = deepcopy(osf_record)

    result = apply_intervention(osf_record, "OSF")

    check(
        "OSF intervention is verified",
        result["outcome"] == VERIFIED,
    )

    check(
        "OSF condition is cleared",
        result["after_conditions"]["OSF"] is False,
    )

    check(
        "OSF resulting wear-torque product is below threshold",
        result["modified_state"]["Tool wear [min]"]
        * result["modified_state"]["Torque [Nm]"]
        <= 11000.0,
    )

    check(
        "OSF original input remains unchanged",
        osf_record == original
        and result["original_state_preserved"],
    )

    check(
        "OSF intervention records PWF cross-fault effect",
        result["cross_fault_effects"]["PWF"]["changed"],
    )

    # --------------------------------------------------
    # 4. TWF intervention
    # --------------------------------------------------

    twf_record = make_record(wear=220.0)
    original = deepcopy(twf_record)

    result = apply_intervention(twf_record, "TWF")

    check(
        "TWF replacement state is verified",
        result["outcome"] == VERIFIED,
    )

    check(
        "TWF simulated wear state is zero",
        result["modified_state"]["Tool wear [min]"] == 0.0,
    )

    check(
        "TWF original input remains unchanged",
        twf_record == original
        and result["original_state_preserved"],
    )

    check(
        "TWF verification scope is replacement-state confirmation",
        result["verification_scope"] == "simulated_replacement_state",
    )

    # --------------------------------------------------
    # 5. Inconclusive intervention
    # --------------------------------------------------

    normal_record = make_record()

    result = apply_intervention(normal_record, "HDF")

    check(
        "Inactive target condition returns INCONCLUSIVE",
        result["outcome"] == INCONCLUSIVE,
    )

    # --------------------------------------------------
    # 6. Input validation
    # --------------------------------------------------

    invalid_fault_rejected = False

    try:
        apply_intervention(make_record(), "UNKNOWN")
    except ValueError:
        invalid_fault_rejected = True

    check(
        "Unsupported fault code is rejected",
        invalid_fault_rejected,
    )

    missing_field_record = make_record()
    del missing_field_record["Torque [Nm]"]

    missing_field_rejected = False

    try:
        apply_intervention(missing_field_record, "PWF")
    except ValueError:
        missing_field_rejected = True

    check(
        "Missing machine-state field is rejected",
        missing_field_rejected,
    )

    invalid_numeric_record = make_record()
    invalid_numeric_record["Torque [Nm]"] = float("nan")

    invalid_numeric_rejected = False

    try:
        apply_intervention(invalid_numeric_record, "PWF")
    except ValueError:
        invalid_numeric_rejected = True

    check(
        "Non-finite sensor value is rejected",
        invalid_numeric_rejected,
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print(f"TOTAL PASSED: {passed}")
    print(f"TOTAL FAILED: {failed}")

    if failed:
        raise SystemExit(
            "VALIDATION FAILED: Investigate failed checks."
        )

    print("\nALL INTERVENTION ENGINE TESTS PASSED")


if __name__ == "__main__":
    main()
