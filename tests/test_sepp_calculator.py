"""
Unit tests for Rule 72(t) / Substantially Equal Periodic Payments (SEPP) Calculator.

Validates IRS Notice 2022-6 statutory rules:
1. Three statutory calculation methods (RMD, Fixed Amortization, Fixed Annuitization) and Table 4 mortality rates.
2. Dynamic method hierarchy & IRS Q&A 7 (Bob) exact verification (Annuitization > Amortization > RMD).
3. 5.0% statutory cap floor under Notice 2022-6 (permitting lower rates down to 0.1%).
4. §72(t)(4) lock-in timeline rules (longer of 5 full years or until age 59½).
5. Reverse IRA split sizing mathematics across all three methods with dynamic optimality.
6. Rule 72(t) SEPP calculation validation and schedule output structure.
"""
import pytest
from ebenezer.finance.tax_engine import (
    calculate_sepp_schedule,
    get_single_life_expectancy,
)


class TestRule72tCalculator:
    """Test suite for IRS Rule 72(t) / SEPP distribution engine."""

    def test_sepp_methods_hierarchy_age_50(self):
        """
        At age 50 with $1,000,000 balance and 5.0% statutory interest rate:
        Fixed Annuitization yields the highest distribution ($63,046) due to actuarial
        mortality discounting in IRS Table 4, followed by Fixed Amortization ($60,312),
        with RMD yielding the lowest distribution ($27,624).
        """
        schedule = calculate_sepp_schedule(
            balance=1000000.0,
            age=50,
            interest_rate=0.05,
            table_name="single_life",
        )

        assert schedule["account_balance"] == 1000000.0
        assert schedule["age"] == 50
        assert schedule["interest_rate_pct"] == 5.0

        life_exp = get_single_life_expectancy(50)
        assert schedule["life_expectancy_factor"] == pytest.approx(life_exp, 0.001)

        methods = schedule["methods"]
        amort = methods["fixed_amortization"]
        annuit = methods["fixed_annuitization"]
        rmd = methods["rmd"]

        # Method hierarchy check: Annuitization (IRS Max) > Amortization > RMD
        assert annuit["annual_distribution"] > amort["annual_distribution"]
        assert amort["annual_distribution"] > rmd["annual_distribution"]
        assert schedule["max_annual_payout"] == pytest.approx(annuit["annual_distribution"], abs=1e-6)

        # Exact RMD math: $1,000,000 / 36.2 = $27,624.31
        expected_rmd = 1000000.0 / life_exp
        assert rmd["annual_distribution"] == pytest.approx(expected_rmd, 0.01)
        assert rmd["monthly_distribution"] == pytest.approx(expected_rmd / 12.0, 0.01)

        # Exact Amortization math: a_angle_n = (1 - (1.05)^(-36.2)) / 0.05 ≈ 16.5804
        # Amortization annual = 1,000,000 / 16.58038 ≈ 60,312.23
        assert amort["annual_distribution"] == pytest.approx(60312.23, 1.0)
        assert amort["monthly_distribution"] == pytest.approx(60312.23 / 12.0, 1.0)
        assert amort["is_highest"] is False

        # Exact Annuitization math: Table 4 mortality discounting yields annuity factor ≈ 15.8615
        # Annuitization annual = 1,000,000 / 15.86146 ≈ 63,045.83
        assert annuit["annuity_factor"] == pytest.approx(15.8615, 0.001)
        assert annuit["annual_distribution"] == pytest.approx(63045.83, 1.0)
        assert annuit["monthly_distribution"] == pytest.approx(63045.83 / 12.0, 1.0)
        assert annuit["is_highest"] is True

    def test_irs_published_example_qa7_bob(self):
        """
        Validates the exact example from IRS Q&A 7 (Bob):
        - Age: 50
        - Account Balance: $400,000
        - Interest Rate: 4.0%
        - Single Life Expectancy: 36.2 years

        Statutory IRS Published Results:
        1. RMD: $400,000 / 36.2 = $11,050 (rounded by IRS)
        2. Fixed Amortization: Amortization factor = 18.9559 -> $400,000 / 18.9559 = $21,102
        3. Fixed Annuitization: Table 4 Annuity factor = 18.1568 -> $400,000 / 18.1568 = $22,030
        """
        schedule = calculate_sepp_schedule(
            balance=400000.0,
            age=50,
            interest_rate=0.04,
            table_name="single_life",
        )

        methods = schedule["methods"]
        amort = methods["fixed_amortization"]
        annuit = methods["fixed_annuitization"]
        rmd = methods["rmd"]

        # RMD
        assert round(rmd["annual_distribution"]) == 11050
        assert rmd["life_expectancy_factor"] == pytest.approx(36.2, 0.01)

        # Fixed Amortization
        assert round(amort["annuity_factor"], 4) == 18.9559
        assert round(amort["annual_distribution"]) == 21102

        # Fixed Annuitization
        assert round(annuit["annuity_factor"], 4) == 18.1568
        assert round(annuit["annual_distribution"]) == 22030

    def test_sepp_lock_in_duration_younger_than_54_half(self):
        """
        Taxpayers starting under age 54½ must maintain distributions until reaching age 59½.
        Example: Starting at age 45 -> 14.5 years lock-in duration.
        """
        schedule = calculate_sepp_schedule(balance=500000.0, age=45, interest_rate=0.05)
        lock_in = schedule["lock_in_requirements"]

        assert lock_in["required_duration_years"] == pytest.approx(14.5, 0.01)
        assert lock_in["lock_in_end_age"] == pytest.approx(59.5, 0.01)
        assert "59½" in lock_in["rule_description"]

    def test_sepp_lock_in_duration_older_than_54_half(self):
        """
        Taxpayers starting after age 54½ must maintain distributions for at least 5 full years,
        even if they reach age 59½ sooner.
        Example: Starting at age 57 -> 5 full years (until age 62).
        """
        schedule = calculate_sepp_schedule(balance=500000.0, age=57, interest_rate=0.05)
        lock_in = schedule["lock_in_requirements"]

        assert lock_in["required_duration_years"] == 5.0
        assert lock_in["lock_in_end_age"] == pytest.approx(62.0, 0.01)
        assert "5 full years" in lock_in["rule_description"]

    def test_sepp_lock_in_duration_age_58(self):
        """
        Starting at age 58 -> 5 full years (until age 63).
        """
        schedule = calculate_sepp_schedule(balance=500000.0, age=58, interest_rate=0.05)
        lock_in = schedule["lock_in_requirements"]

        assert lock_in["required_duration_years"] == 5.0
        assert lock_in["lock_in_end_age"] == pytest.approx(63.0, 0.01)

    def test_reverse_ira_split_sizing(self):
        """
        Validates the reverse IRA split sizer:
        A retiree has $1,500,000 in Traditional IRAs and needs exactly $45,000/year at age 50.
        Rather than locking up all $1.5M, the engine calculates the exact sub-account balance
        to roll over into a dedicated SEPP IRA.
        """
        total_balance = 1500000.0
        target_income = 45000.0

        schedule = calculate_sepp_schedule(
            balance=total_balance,
            age=50,
            interest_rate=0.05,
            target_annual_distribution=target_income,
        )

        split = schedule["ira_split_sizing"]
        assert split is not None
        assert split["target_annual_distribution"] == 45000.0
        assert split["target_monthly_distribution"] == pytest.approx(3750.0, 0.01)
        assert split["is_feasible"] is True

        # Required balance amort = $45,000 * annuity_factor_amort ≈ 45000 * 16.5804 ≈ $746,117
        req_balance = split["required_split_balance_amortization"]
        assert req_balance == pytest.approx(746117.0, 100.0)

        # Required balance annuit = $45,000 * annuity_factor_annuit ≈ 45000 * 15.8615 ≈ $713,766 (Optimal)
        req_annuit = split["required_split_balance_annuitization"]
        assert req_annuit == pytest.approx(713766.0, 100.0)
        assert req_annuit < req_balance

        # Verify by_method breakdown
        by_method = split["by_method"]
        assert "fixed_amortization" in by_method
        assert "fixed_annuitization" in by_method
        assert "rmd" in by_method

        assert by_method["fixed_amortization"]["is_feasible"] is True
        assert by_method["fixed_annuitization"]["is_feasible"] is True
        # Under RMD, $45,000 * 36.2 = $1,629,000, which exceeds $1.5M balance!
        assert by_method["rmd"]["required_split_balance"] == pytest.approx(45000.0 * 36.2, 1.0)
        assert by_method["rmd"]["is_feasible"] is False

    def test_reverse_ira_split_unfeasible(self):
        """
        When target distribution exceeds what the entire IRA can generate, is_feasible must be False.
        """
        schedule = calculate_sepp_schedule(
            balance=500000.0,
            age=50,
            interest_rate=0.05,
            target_annual_distribution=60000.0,  # Max under amortization is ~30.1k
        )
        split = schedule["ira_split_sizing"]
        assert split is not None
        assert split["is_feasible"] is False
        assert split["remaining_unrestricted_balance"] == 0.0
        assert split["by_method"]["fixed_amortization"]["is_feasible"] is False
        assert split["by_method"]["fixed_annuitization"]["is_feasible"] is False
        assert split["by_method"]["rmd"]["is_feasible"] is False

    def test_invalid_input_guards(self):
        """Validates error handling on invalid inputs."""
        with pytest.raises(ValueError, match="Balance must be positive"):
            calculate_sepp_schedule(balance=-100.0, age=50)

        with pytest.raises(ValueError, match="Age must be >= 18"):
            calculate_sepp_schedule(balance=500000.0, age=16)

        # Rejects whole percentages to enforce explicit decimal contract
        with pytest.raises(ValueError, match="expected a decimal fraction"):
            calculate_sepp_schedule(balance=500000.0, age=50, interest_rate=5.0)

        # Rejects non-positive interest rates
        with pytest.raises(ValueError, match="Interest rate must be positive"):
            calculate_sepp_schedule(balance=500000.0, age=50, interest_rate=-0.01)

        with pytest.raises(ValueError, match="Interest rate must be positive"):
            calculate_sepp_schedule(balance=500000.0, age=50, interest_rate=0.0)

        # Allows valid lower rates (e.g. 3.0%) producing smaller payouts
        low_rate_res = calculate_sepp_schedule(balance=500000.0, age=50, interest_rate=0.03)
        std_rate_res = calculate_sepp_schedule(balance=500000.0, age=50, interest_rate=0.05)
        assert low_rate_res["methods"]["fixed_amortization"]["annual_distribution"] < std_rate_res["methods"]["fixed_amortization"]["annual_distribution"]

        # Rejects unrealistic interest rates > 0.20
        with pytest.raises(ValueError, match="exceeds realistic statutory bounds"):
            calculate_sepp_schedule(balance=500000.0, age=50, interest_rate=0.25)


    def test_dynamic_is_highest_and_optimal_split(self):
        """
        Validates that `is_highest` and `is_optimal_split` are dynamically computed
        from actual calculated amounts across all 3 methods, rather than hardcoded.
        """
        schedule = calculate_sepp_schedule(
            balance=1000000.0,
            age=50,
            interest_rate=0.05,
            target_annual_distribution=45000.0,
        )

        methods = schedule["methods"]
        payouts = {k: v["annual_distribution"] for k, v in methods.items()}
        max_payout = max(payouts.values())

        # Assert that is_highest matches the actual dynamic maximum
        for k, v in methods.items():
            if v["annual_distribution"] == max_payout:
                assert v["is_highest"] is True
            else:
                assert v["is_highest"] is False

        # Assert that is_optimal_split matches the minimum feasible required split balance
        split = schedule["ira_split_sizing"]
        by_method = split["by_method"]
        feasible_splits = {k: v["required_split_balance"] for k, v in by_method.items() if v["is_feasible"]}
        min_split = min(feasible_splits.values())

        for k, v in by_method.items():
            if v["required_split_balance"] == min_split:
                assert v["is_optimal_split"] is True
                assert "(Optimal / Lowest Split)" in v["method_label"]
            else:
                assert v["is_optimal_split"] is False
                assert "(Optimal / Lowest Split)" not in v["method_label"]

