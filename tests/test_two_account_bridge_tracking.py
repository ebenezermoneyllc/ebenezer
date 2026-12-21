import pytest
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_FILING_JOINTLY,
)

def test_two_account_penalty_free_primary_drawdown():
    """
    Test that when primary spouse is age 60 and younger spouse is age 55 (diff = -5)
    with 50% of Trad balance in younger spouse's account:
    - Primary Traditional IRA balance is drawn penalty-free first.
    - Younger spouse's Traditional IRA balance remains untouched and compounds.
    """
    trad_bal = 1_000_000.0
    retirement_age = 60
    final_age = 65
    target_spend = 60_000.0
    spouse_age_diff = -5
    younger_share = 0.50  # $500k primary, $500k younger

    results = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_share,
        do_conversions=False,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=False,
        silent=True,
        legacy_tax_rate=0.20,
        enable_sepp=False
    )

    assert len(results) == (final_age - retirement_age)
    for r in results:
        # Since annual spend is ~$60k-$75k with taxes, $500k primary is sufficient for first few years
        # Primary spouse is >= 60, so penalty should be 0.0 while drawing from primary account
        if r.start_trad_primary_bal > r.total_trad_withdrawal:
            assert r.penalty == 0.0, f"Expected 0 penalty at age {r.age} when drawing from primary account"
            assert r.w_younger_trad == 0.0, f"Expected 0 younger trad withdrawal at age {r.age}"
            assert r.trad_younger_bal > r.start_trad_younger_bal, "Younger trad balance should have compounded"


def test_two_account_all_in_younger_spouse_incurs_penalty():
    """
    Test that if 100% of Trad balance is in younger spouse's account (age 55 when primary is 60),
    all traditional withdrawals before younger spouse turns 60 incur the 10% penalty.
    """
    trad_bal = 500_000.0
    retirement_age = 60
    final_age = 63
    target_spend = 50_000.0
    spouse_age_diff = -5
    younger_share = 1.0  # 100% in younger spouse

    results = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.03,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_share,
        do_conversions=False,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=False,
        silent=True,
        legacy_tax_rate=0.20,
        enable_sepp=False
    )

    for r in results:
        # Primary is 60-62, younger spouse is 55-57 (<60)
        # All traditional withdrawals must incur 10% penalty
        if r.total_trad_withdrawal > 0:
            expected_penalty = 0.10 * r.total_trad_withdrawal
            assert abs(r.penalty - expected_penalty) < 1.0, f"Expected penalty {expected_penalty}, got {r.penalty}"


def test_naive_simulator_two_account_continuity_and_priority():
    """
    Verify naive bridge simulator correctly tracks both accounts and satisfies balance continuity.
    """
    trad_bal = 600_000.0
    roth_bal = 100_000.0
    cash_bal = 50_000.0
    target_spend = 60_000.0
    retirement_age = 58
    final_age = 66
    spouse_age_diff = -4
    younger_share = 0.50

    naive_res = simulate_naive_bridge_withdrawal(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.04,
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        state="CO",
        household_size=2,
        market_premium=14000.0,
        cash_percent_cash=0.5,
        avoid_medicaid=False,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_share,
        supplemental_income=0.0
    )

    assert len(naive_res) == (final_age - retirement_age)
    for r in naive_res:
        # Verification is automatically executed inside simulate_naive_bridge_withdrawal,
        # so reaching here means all continuity checks passed.
        assert r.trad_bal >= 0.0
        assert r.trad_primary_bal >= 0.0
        assert r.trad_younger_bal >= 0.0


def test_single_filing_defense_in_depth():
    """
    Test that if filing status is single, spouse age diff and younger trad share
    have no effect even if non-zero values are passed.
    """
    trad_bal = 500_000.0
    retirement_age = 60
    final_age = 65
    target_spend = 50_000.0

    # Passing single with non-zero spouse params
    res_single = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=14000.0,
        spouse_age_diff=-10,
        younger_spouse_trad_share=0.80,
        do_conversions=False,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=False,
        silent=True,
        legacy_tax_rate=0.20,
        enable_sepp=False
    )

    for r in res_single:
        # At age 60+, a single filer has 0 penalty
        assert r.penalty == 0.0


def test_two_account_roth_conversion():
    """
    Test that when do_conversions=True with married filing jointly and a younger spouse:
    - Conversions and withdrawals draw from primary Traditional IRA balance penalty-free first.
    - Younger spouse's balance compounds tax-deferred and avoids Rule 72(t) penalties.
    - Full mathematical verification passes across the multi-decade trajectory.
    """
    trad_bal = 1_200_000.0
    retirement_age = 60
    final_age = 75
    target_spend = 70_000.0
    spouse_age_diff = -5
    younger_share = 0.50

    results = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=50_000.0,
        cash_bal=50_000.0,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.04,
        ss_benefit=40_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_share,
        do_conversions=True,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=True,
        silent=True,
        legacy_tax_rate=0.20,
        enable_sepp=False
    )

    assert len(results) == (final_age - retirement_age)
    total_conversions = sum(r.actual_conversion for r in results)
    assert total_conversions >= 0.0
    for r in results:
        assert r.trad_bal >= 0.0
        assert r.trad_primary_bal >= 0.0
        assert r.trad_younger_bal >= 0.0
        # When primary balance covers non-conversion + conversion draws, penalty is 0.0
        if r.start_trad_primary_bal > (r.total_trad_withdrawal + r.actual_conversion):
            assert r.penalty == 0.0




def test_normalize_filing_status_validation():
    """
    Test that normalize_filing_status:
    1. Correctly accepts canonical constants.
    2. Raises explicit ValueError on non-canonical aliases per Rule 29.
    """
    from ebenezer.finance.tax_engine import (
        normalize_filing_status,
        FILING_STATUS_SINGLE,
        FILING_STATUS_MARRIED_FILING_JOINTLY,
        FILING_STATUS_MARRIED_FILING_SEPARATELY,
        FILING_STATUS_HEAD_OF_HOUSEHOLD,
    )

    # Valid canonical mappings
    assert normalize_filing_status("single") == FILING_STATUS_SINGLE
    assert normalize_filing_status("SINGLE") == FILING_STATUS_SINGLE
    assert normalize_filing_status("") == FILING_STATUS_SINGLE
    assert normalize_filing_status(None) == FILING_STATUS_SINGLE

    assert normalize_filing_status("married_filing_jointly") == FILING_STATUS_MARRIED_FILING_JOINTLY
    assert normalize_filing_status("MARRIED_FILING_JOINTLY") == FILING_STATUS_MARRIED_FILING_JOINTLY

    assert normalize_filing_status("married_filing_separately") == FILING_STATUS_MARRIED_FILING_SEPARATELY
    assert normalize_filing_status("head_of_household") == FILING_STATUS_HEAD_OF_HOUSEHOLD

    # Non-canonical aliases and invalid mappings must raise ValueError
    with pytest.raises(ValueError, match="Unrecognized filing status"):
        normalize_filing_status("married_joint")
    with pytest.raises(ValueError, match="Unrecognized filing status"):
        normalize_filing_status("mfj")
    with pytest.raises(ValueError, match="Unrecognized filing status"):
        normalize_filing_status("mfs")
    with pytest.raises(ValueError, match="Unrecognized filing status"):
        normalize_filing_status("hoh")
    with pytest.raises(ValueError, match="Unrecognized filing status"):
        normalize_filing_status("invalid_status")
    with pytest.raises(ValueError, match="Unrecognized filing status"):
        normalize_filing_status("corporate")


def test_younger_spouse_age_60_transition_phases():
    """
    Test the multi-phase boundary transition as a couple ages from:
    - Phase 1: Primary < 60, Younger < 60 (All Trad withdrawals incur 10% penalty)
    - Phase 2: Primary >= 60, Younger < 60 (Primary penalty-free; younger penalized if drawn)
    - Phase 3: Primary >= 65, Younger >= 60 (Both penalty-free; 0% penalty across all accounts)
    """
    trad_bal = 1_000_000.0
    retirement_age = 58
    final_age = 68
    target_spend = 60_000.0
    spouse_age_diff = -5  # Younger spouse is 5 years younger (age 53 at start)
    younger_share = 0.40  # $600k primary, $400k younger

    results = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_share,
        do_conversions=False,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=False,
        silent=True,
        legacy_tax_rate=0.20,
        enable_sepp=False
    )

    assert len(results) == (final_age - retirement_age)

    for r in results:
        age = r.age
        younger_age = age + spouse_age_diff

        if age < 60:
            # Phase 1: Primary is under 60 -> all Trad draws penalized
            if r.total_trad_withdrawal > 0:
                assert r.penalty > 0.0, f"Expected penalty at age {age}"
                assert abs(r.penalty - (0.10 * r.total_trad_withdrawal)) < 1.0
        elif younger_age < 60:
            # Phase 2: Primary is >= 60, but younger is < 60
            if r.start_trad_primary_bal >= r.total_trad_withdrawal:
                # Drawn purely from primary account -> penalty is 0
                assert r.penalty == 0.0, f"Expected 0 penalty at primary age {age} (drawing from primary)"
                assert r.w_younger_trad == 0.0
            else:
                # Spilled over to younger account -> younger portion penalized
                assert r.w_younger_trad > 0.0
                expected_pen = 0.10 * r.w_younger_trad
                assert abs(r.penalty - expected_pen) < 1.0
        else:
            # Phase 3: Both primary (>=65) and younger (>=60) are penalty-free
            assert r.penalty == 0.0, f"Expected 0 penalty at primary age {age} (younger age {younger_age} >= 60)"


def test_combined_supplemental_income_and_two_account_mfj():
    """
    Test simulation with simultaneous:
    - Married Filing Jointly with 5-year spouse age gap & 50% younger Trad share
    - Supplemental income active between ages 60 and 65
    - Mathematical balance continuity and expense coverage verification
    """
    trad_bal = 900_000.0
    roth_bal = 100_000.0
    cash_bal = 50_000.0
    target_spend = 80_000.0
    supp_income = 35_000.0
    supp_start = 60
    supp_end = 65
    retirement_age = 58
    final_age = 70

    results = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.04,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        spouse_age_diff=-5,
        younger_spouse_trad_share=0.50,
        do_conversions=True,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=True,
        silent=True,
        legacy_tax_rate=0.20,
        supplemental_income=supp_income,
        supplemental_income_start_age=supp_start,
        supplemental_income_end_age=supp_end,
        enable_sepp=False
    )

    assert len(results) == (final_age - retirement_age)

    for r in results:
        age = r.age
        if supp_start <= age < supp_end:
            assert r.supplemental_income == supp_income
        else:
            assert r.supplemental_income == 0.0

        assert r.trad_bal >= 0.0
        assert r.trad_primary_bal >= 0.0
        assert r.trad_younger_bal >= 0.0


def test_two_account_same_age_spouses():
    """
    Test MFJ with spouse_age_diff = 0 (same age):
    Both accounts become penalty-free simultaneously at age 60.
    """
    trad_bal = 600_000.0
    retirement_age = 59
    final_age = 63
    target_spend = 50_000.0

    results = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.50,
        do_conversions=False,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=False,
        silent=True,
        legacy_tax_rate=0.20,
        enable_sepp=False
    )

    for r in results:
        age = r.age
        if age < 60:
            assert r.penalty > 0.0
        else:
            assert r.penalty == 0.0


def test_calculate_rule72t_penalty_unit():
    """
    Direct unit tests for calculate_rule72t_penalty canonical helper.
    """
    from ebenezer.finance.tax_engine import calculate_rule72t_penalty

    # Edge cases: None age or 0 withdrawal
    assert calculate_rule72t_penalty(0.0, 55, "single") == 0.0
    assert calculate_rule72t_penalty(50000.0, None, "single") == 0.0
    assert calculate_rule72t_penalty(-1000.0, 55, "single") == 0.0

    # Single filer: Under 60 -> 10%
    assert calculate_rule72t_penalty(50000.0, 55, "single") == 5000.0
    # Single filer: Age 60+ -> 0
    assert calculate_rule72t_penalty(50000.0, 60, "single") == 0.0
    assert calculate_rule72t_penalty(50000.0, 65, "single") == 0.0

    # MFJ: Both under 60 (Primary 58, Younger 53) -> 10% on full withdrawal
    assert calculate_rule72t_penalty(60000.0, 58, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=-5) == 6000.0

    # MFJ: Primary 62 (>=60), Younger 57 (<60)
    # Case A: Sufficient primary available ($100k available, $40k drawn) -> 0 penalty
    assert calculate_rule72t_penalty(
        40000.0, 62, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=-5, primary_trad_available=100000.0
    ) == 0.0

    # Case B: Primary available $30k, $50k drawn -> $20k spillover from younger -> $2k penalty
    assert calculate_rule72t_penalty(
        50000.0, 62, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=-5, primary_trad_available=30000.0
    ) == 2000.0

    # Case C: Primary balance exhausted ($0 available), $50k drawn from younger -> $5k penalty
    assert calculate_rule72t_penalty(
        50000.0, 62, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=-5, primary_trad_available=0.0
    ) == 5000.0

    # Case D: Younger share fallback (50% share, $60k drawn) -> $30k penalized -> $3k penalty
    assert calculate_rule72t_penalty(
        60000.0, 62, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=-5, younger_spouse_trad_share=0.50
    ) == 3000.0

    # MFJ: Older Spouse (diff +5: Primary 55, Older Spouse 60)
    # Primary is under 60 -> penalized
    assert calculate_rule72t_penalty(50000.0, 55, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=5) == 5000.0
    # Primary reaches 60 (Older Spouse is 65, both >= 60) -> 0 penalty
    assert calculate_rule72t_penalty(50000.0, 60, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=5) == 0.0
    assert calculate_rule72t_penalty(50000.0, 65, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=5) == 0.0

    # MFJ: Same Age Spouses (diff 0)
    # Under 60 -> penalized
    assert calculate_rule72t_penalty(50000.0, 55, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=0) == 5000.0
    # Age 60+ -> 0 penalty
    assert calculate_rule72t_penalty(50000.0, 60, FILING_STATUS_MARRIED_FILING_JOINTLY, spouse_age_diff=0) == 0.0

    # SEPP limit: $30k drawn with $20k SEPP exemption -> $10k excess penalized -> $1,000 penalty
    assert calculate_rule72t_penalty(
        30000.0, 55, "single", sepp_limit=20000.0
    ) == 1000.0

    # SEPP limit covering entire draw -> 0 penalty
    assert calculate_rule72t_penalty(
        20000.0, 55, "single", sepp_limit=25000.0
    ) == 0.0


def test_p0_13_rule72t_under_60_primary_with_older_spouse_and_partner_swap_symmetry():
    """
    Verifies P0-13:
    1. When primary is under 60 and spouse is 60+, `primary_trad_available` is the
       under-60 primary's balance and does NOT grant a penalty-free exemption when
       `younger_spouse_trad_share == 0.0` (exact bug reproduction: $4,000 penalty).
    2. Partner-swap symmetry holds across `share in {0.0, 0.25, 0.50, 0.75, 1.0}` for
       both `calculate_rule72t_penalty` and `evaluate_annual_friction_state`.
    """
    from ebenezer.finance.tax_engine import (
        calculate_rule72t_penalty,
        evaluate_annual_friction_state,
    )

    # Exact bug reproduction from audit report
    pen_bug = calculate_rule72t_penalty(
        40_000.0,
        55,
        FILING_STATUS_MARRIED_FILING_JOINTLY,
        spouse_age_diff=7,
        primary_trad_available=100_000.0,
        younger_spouse_trad_share=0.0,
    )
    assert pen_bug == pytest.approx(4_000.0, abs=1e-6)

    # Partner-swap symmetry across shares
    total_trad = 100_000.0
    withdrawal = 60_000.0
    for younger_share in (0.0, 0.25, 0.50, 0.75, 1.0):
        older_bal = total_trad * (1.0 - younger_share)
        younger_bal = total_trad * younger_share
        expected_pen = max(0.0, withdrawal - older_bal) * 0.10

        # A: Primary 62 (older), Spouse 55 (younger)
        pen_a = calculate_rule72t_penalty(
            withdrawal,
            62,
            FILING_STATUS_MARRIED_FILING_JOINTLY,
            spouse_age_diff=-7,
            primary_trad_available=older_bal,
            younger_spouse_trad_share=younger_share,
            spouse_trad_available=younger_bal,
        )
        # B: Swapped — Primary 55 (younger), Spouse 62 (older)
        pen_b = calculate_rule72t_penalty(
            withdrawal,
            55,
            FILING_STATUS_MARRIED_FILING_JOINTLY,
            spouse_age_diff=7,
            primary_trad_available=younger_bal,
            younger_spouse_trad_share=(1.0 - younger_share),
            spouse_trad_available=older_bal,
        )
        # C: Swapped with only `primary_trad_available` provided (inferred via share)
        pen_c = calculate_rule72t_penalty(
            withdrawal,
            55,
            FILING_STATUS_MARRIED_FILING_JOINTLY,
            spouse_age_diff=7,
            primary_trad_available=younger_bal,
            younger_spouse_trad_share=(1.0 - younger_share),
        )
        assert pen_a == pytest.approx(expected_pen, abs=1e-6)
        assert pen_b == pytest.approx(expected_pen, abs=1e-6)
        assert pen_c == pytest.approx(expected_pen, abs=1e-6)

        # Friction-state partner-swap symmetry (scalar legacy path)
        fric_a = evaluate_annual_friction_state(
            age=62,
            gross_ordinary_income=withdrawal,
            realized_ltcg=0.0,
            total_trad_withdrawal=withdrawal,
            state="TX",
            filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
            household_size=2,
            spouse_age_diff=-7,
            younger_spouse_trad_share=younger_share,
            trad_bal=total_trad,
            market_premium=0.0,
        )
        fric_b = evaluate_annual_friction_state(
            age=55,
            gross_ordinary_income=withdrawal,
            realized_ltcg=0.0,
            total_trad_withdrawal=withdrawal,
            state="TX",
            filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
            household_size=2,
            spouse_age_diff=7,
            younger_spouse_trad_share=(1.0 - younger_share),
            trad_bal=total_trad,
            market_premium=0.0,
        )
        assert fric_a.penalty == pytest.approx(expected_pen, abs=1e-6)
        assert fric_b.penalty == pytest.approx(expected_pen, abs=1e-6)


def test_two_account_older_spouse_simulation():
    """
    Test full simulation for Married Filing Jointly with an older spouse (spouse_age_diff = +5).
    - Under age 60, any Traditional draw incurs 10% penalty.
    - At age 60+, both primary (60) and spouse (65) are >= 60, so penalty is strictly 0.0.
    """
    results = run_tube_solve_withdrawal(
        trad_bal=1000000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=60000.0,
        retirement_age=55,
        final_age=70,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        spouse_age_diff=5,  # Spouse is 5 years older (60 at primary age 55)
        younger_spouse_trad_share=0.0,
        do_conversions=False,
        cash_percent_cash=0.5,
        avoid_medicaid_for_non_seniors=False,
        silent=True,
        legacy_tax_rate=0.20,
        enable_sepp=False
    )

    for r in results:
        age = r.age
        if age < 60:
            assert r.penalty > 0.0, f"Expected penalty at primary age {age} < 60"
        else:
            assert r.penalty == 0.0, f"Expected 0 penalty at primary age {age} >= 60 with older spouse"


def test_primary_account_depletion_early_spillover_to_younger():
    """
    Test scenario where Primary spouse has a modest Traditional balance ($120k)
    and Younger spouse has a large Traditional balance ($380k, 76% share).
    Retirement at primary age 60 (younger spouse age 55). Target spend = $60k.
    - In Year 1 (primary age 60), primary balance ($120k) covers the ~$67k draw -> 0 penalty.
      Primary Traditional balance is reduced to ~$53k.
    - In Year 2 (primary age 61), primary balance ($53k) is exhausted to $0, and remaining draw
      spills over into younger spouse -> incurs 10% penalty.
    - In Years 3-5 (primary age 62-64, younger age 57-59), primary balance is $0.
      Draws must come entirely from younger spouse -> incurs 10% penalty.
    - In Year 6+ (primary age 65+, younger spouse age 60+), younger spouse turns 60.
      Draws become 100% penalty-free -> 0 penalty.
    """

    results = simulate_naive_bridge_withdrawal(
        trad_bal=500000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=60000.0,
        retirement_age=60,
        final_age=67,
        real_return=0.0,  # 0% return for exact deterministic arithmetic
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        state="CO",
        household_size=2,
        market_premium=14000.0,
        cash_percent_cash=0.5,
        avoid_medicaid=False,
        spouse_age_diff=-5,  # Younger spouse is 55 at start
        younger_spouse_trad_share=0.76  # Primary=$120k, Younger=$380k
    )

    assert len(results) == 7

    # Year 1 (Age 60, Younger 55): Primary has $120k. Spend + tax is drawn from Primary.
    y1 = results[0]
    assert y1.age == 60
    assert y1.w_primary_trad > 0.0
    assert y1.start_trad_primary_bal == 120000.0
    assert y1.start_trad_younger_bal == 380000.0
    assert y1.penalty == 0.0  # Fully absorbed by Primary ($120k > draw)

    # Year 2 (Age 61, Younger 56): Primary balance is exhausted to $0, spillover to Younger occurs.
    y2 = results[1]
    assert y2.age == 61
    assert y2.trad_primary_bal == 0.0           # Primary balance exhausted
    assert y2.w_younger_trad > 0.0               # Must draw spillover from younger spouse
    assert y2.penalty > 0.0                      # Incurs 10% penalty on younger draw
    assert abs(y2.penalty - (0.10 * y2.w_younger_trad)) < 0.01

    # Year 5 (Age 64, Younger 59): Younger spouse is still 59 (< 60), so still penalized
    y5 = results[4]
    assert y5.age == 64
    assert y5.penalty > 0.0
    assert abs(y5.penalty - (0.10 * y5.w_younger_trad)) < 0.01

    # Year 6 (Age 65, Younger 60): Younger spouse turns 60! Penalty drops to exactly 0.0
    y6 = results[5]
    assert y6.age == 65
    assert y6.penalty == 0.0

    # Year 7 (Age 66, Younger 61): Both >= 60, penalty is strictly 0.0
    y7 = results[6]
    assert y7.age == 66
    assert y7.penalty == 0.0


def test_primary_account_large_younger_account_untouched():
    """
    Test scenario where Primary spouse has a dominant Traditional balance ($900k)
    and Younger spouse has a small balance ($100k, 10% share).
    Retirement at primary age 60 (younger spouse age 55). Target spend = $50k.
    - Primary balance ($900k) easily funds all withdrawals from Age 60 to 65.
    - Younger spouse's balance is NEVER touched during the penalty window (55-59).
    - Penalty is strictly 0.0 across all years.
    """

    results = simulate_naive_bridge_withdrawal(
        trad_bal=1000000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=50000.0,
        retirement_age=60,
        final_age=67,
        real_return=0.04,
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        state="CO",
        household_size=2,
        market_premium=14000.0,
        cash_percent_cash=0.5,
        avoid_medicaid=False,
        spouse_age_diff=-5,  # Younger spouse is 55 at start
        younger_spouse_trad_share=0.10  # Primary=$900k, Younger=$100k
    )

    for r in results:
        # Younger spouse is never touched prior to age 60
        if r.age < 65:
            assert r.w_younger_trad == 0.0, f"Younger spouse was touched prematurely at age {r.age}"
            assert r.penalty == 0.0, f"Penalty was incurred at age {r.age}"
        else:
            assert r.penalty == 0.0

