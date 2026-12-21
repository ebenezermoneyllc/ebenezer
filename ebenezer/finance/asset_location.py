"""
Constant-Risk Household Tax Location & Taxable Yield Allocation for Ebenezer Money.

Allocates a constant household target asset mix `(w_stock, w_bond, w_cash)` across
`Traditional`, `Roth` (including `HSA`), and `Taxable` buckets in either scalar `float`
or broadcasted `np.ndarray` (1D/3D/4D DP tensor) form while preserving exact aggregate
household dollar exposure and growth (`T_grown + R_grown + C_grown == W * (1 + r_portfolio)`):

  1. `"tax_efficient"` (default):
     - Liquid `Cash` (`K_tot = w_cash * W`): `Taxable` first, then `Traditional`, then `Roth`.
     - Ordinary-income `Bonds` (`B_tot = w_bond * W`): remaining `Traditional` first,
       then remaining `Taxable`, then remaining `Roth`.
     - Growth `Stocks` (`S_tot = w_stock * W`): remaining `Roth`, `Taxable`, and `Traditional`
       capacities.
  2. `"uniform"`:
     - Every bucket holds the identical `(w_stock, w_bond, w_cash)` mix.

Derives taxable ordinary interest (`B_tax * y_bond + K_tax * y_cash`) and taxable
qualified dividends (`S_tax * y_stock_div`) directly from the assets physically
held in the `Taxable` bucket.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple, Union

import numpy as np

ASSET_LOCATION_MODE_TAX_EFFICIENT: str = "tax_efficient"
ASSET_LOCATION_MODE_UNIFORM: str = "uniform"
VALID_ASSET_LOCATION_MODES: Tuple[str, str] = (
    ASSET_LOCATION_MODE_TAX_EFFICIENT,
    ASSET_LOCATION_MODE_UNIFORM,
)
DEFAULT_ASSET_LOCATION_MODE: str = ASSET_LOCATION_MODE_TAX_EFFICIENT

ScalarOrArray = Union[float, np.ndarray]


def normalize_asset_location_mode(
    mode: Optional[str],
    *,
    strict: bool = True,
) -> str:
    """Validates and normalizes an asset-location mode (`'tax_efficient'` or `'uniform'`)."""
    if mode is None:
        return DEFAULT_ASSET_LOCATION_MODE
    if not isinstance(mode, str):
        if strict:
            raise ValueError(
                f"Invalid asset_location_mode {mode!r}; expected one of {VALID_ASSET_LOCATION_MODES}."
            )
        return DEFAULT_ASSET_LOCATION_MODE
    clean = mode.strip().lower()
    if clean in VALID_ASSET_LOCATION_MODES:
        return clean
    if not strict and clean == "":
        return DEFAULT_ASSET_LOCATION_MODE
    raise ValueError(
        f"Invalid asset_location_mode {mode!r}; expected one of {VALID_ASSET_LOCATION_MODES}."
    )


def _validate_finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite; got {fval}.")
    return fval


def resolve_implied_sleeve_returns(
    r_portfolio: float,
    w_stock: float,
    w_bond: float,
    w_cash: float,
    r_bond: float,
    r_cash: float,
    *,
    r_stock_override: Optional[float] = None,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Normalizes `(w_stock, w_bond, w_cash)` and resolves `(ws, wb, wk, r_stock_eff, r_bond_eff, r_cash_eff, r_port_eff)`
    such that `ws * r_stock_eff + wb * r_bond_eff + wk * r_cash_eff == r_port_eff` to machine precision.
    """
    r_port_f = _validate_finite_scalar(r_portfolio, "r_portfolio")
    ws_raw = _validate_finite_scalar(w_stock, "w_stock")
    wb_raw = _validate_finite_scalar(w_bond, "w_bond")
    wk_raw = _validate_finite_scalar(w_cash, "w_cash")
    r_bond_f = _validate_finite_scalar(r_bond, "r_bond")
    r_cash_f = _validate_finite_scalar(r_cash, "r_cash")

    if ws_raw < 0.0 or wb_raw < 0.0 or wk_raw < 0.0:
        raise ValueError(
            f"Sleeve weights must be non-negative; got w_stock={ws_raw}, w_bond={wb_raw}, w_cash={wk_raw}."
        )

    w_sum = ws_raw + wb_raw + wk_raw
    if w_sum <= 1e-12:
        ws, wb, wk = 1.0, 0.0, 0.0
    else:
        ws = ws_raw / w_sum
        wb = wb_raw / w_sum
        wk = wk_raw / w_sum

    if r_stock_override is not None:
        r_stock_eff = _validate_finite_scalar(r_stock_override, "r_stock_override")
        r_bond_eff = r_bond_f
        r_cash_eff = r_cash_f
        r_port_eff = ws * r_stock_eff + wb * r_bond_eff + wk * r_cash_eff
        return ws, wb, wk, r_stock_eff, r_bond_eff, r_cash_eff, r_port_eff

    if ws > 1e-6:
        r_bond_eff = r_bond_f
        r_cash_eff = r_cash_f
        r_stock_eff = (r_port_f - wb * r_bond_eff - wk * r_cash_eff) / ws
        if r_stock_eff < -1.0 and r_port_f >= -1.0:
            r_stock_eff = -1.0
            fi_weight = wb + wk
            if fi_weight > 1e-12:
                fi_shift = (r_port_f - ws * r_stock_eff - (wb * r_bond_f + wk * r_cash_f)) / fi_weight
                r_bond_eff = max(-1.0, r_bond_f + fi_shift)
                r_cash_eff = max(-1.0, r_cash_f + fi_shift)
                rem_res = r_port_f - (ws * r_stock_eff + wb * r_bond_eff + wk * r_cash_eff)
                if abs(rem_res) > 1e-15:
                    if wb >= wk and wb > 1e-12:
                        r_bond_eff = max(-1.0, r_bond_eff + rem_res / wb)
                    elif wk > 1e-12:
                        r_cash_eff = max(-1.0, r_cash_eff + rem_res / wk)
    else:
        r_stock_eff = r_port_f
        fi_weight = wb + wk
        if fi_weight > 1e-12:
            fi_shift = (r_port_f * (1.0 - ws) - (wb * r_bond_f + wk * r_cash_f)) / fi_weight
            r_bond_eff = r_bond_f + fi_shift
            r_cash_eff = r_cash_f + fi_shift
        else:
            r_bond_eff = r_port_f
            r_cash_eff = r_port_f

    return ws, wb, wk, r_stock_eff, r_bond_eff, r_cash_eff, r_port_f


def compute_implied_equity_real_return(
    r_portfolio: float,
    w_stock: float,
    w_bond: float,
    w_cash: float,
    r_bond: float,
    r_cash: float,
) -> float:
    """
    Solves for the implied real equity return `r_stock` that reconciles the portfolio's
    real return `r_portfolio` with fixed-income real returns `(r_bond, r_cash)`.
    """
    _, _, _, r_stock_eff, _, _, _ = resolve_implied_sleeve_returns(
        r_portfolio=r_portfolio,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
    )
    return float(r_stock_eff)


@dataclass(frozen=True)
class HouseholdAssetLocationResult:
    """Scalar- or `np.ndarray`-polymorphic household sleeve placement, growth, and taxable yields."""

    trad_stock: ScalarOrArray
    trad_bond: ScalarOrArray
    trad_cash: ScalarOrArray
    roth_stock: ScalarOrArray
    roth_bond: ScalarOrArray
    roth_cash: ScalarOrArray
    taxable_stock: ScalarOrArray
    taxable_bond: ScalarOrArray
    taxable_cash: ScalarOrArray
    trad_grown: ScalarOrArray
    roth_grown: ScalarOrArray
    taxable_grown: ScalarOrArray
    r_trad_eff: ScalarOrArray
    r_roth_eff: ScalarOrArray
    r_taxable_eff: ScalarOrArray
    r_stock_eff: float
    r_bond_eff: float
    r_cash_eff: float
    r_portfolio_eff: float
    taxable_ordinary_interest: ScalarOrArray
    taxable_qualified_dividends: ScalarOrArray


def allocate_household_sleeves_across_buckets(
    trad_bal: ScalarOrArray,
    roth_bal: ScalarOrArray,
    taxable_bal: ScalarOrArray,
    r_portfolio: float,
    w_stock: float = 1.0,
    w_bond: float = 0.0,
    w_cash: float = 0.0,
    r_bond: float = 0.0,
    r_cash: float = 0.0,
    y_bond: float = 0.0,
    y_cash: float = 0.0,
    y_stock_div: float = 0.0,
    mode: str = DEFAULT_ASSET_LOCATION_MODE,
    *,
    r_stock_override: Optional[float] = None,
) -> HouseholdAssetLocationResult:
    """
    Allocates `(w_stock, w_bond, w_cash)` across `(trad_bal, roth_bal, taxable_bal)` in either
    scalar `float` or broadcasted `np.ndarray` mode, returning per-bucket sleeve holdings,
    grown balances, effective bucket returns, and taxable ordinary interest & qualified dividends.
    """
    norm_mode = normalize_asset_location_mode(mode, strict=True)
    ws, wb, wk, r_s, r_b, r_k, r_port_eff = resolve_implied_sleeve_returns(
        r_portfolio=r_portfolio,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
        r_stock_override=r_stock_override,
    )
    yb = max(0.0, _validate_finite_scalar(y_bond, "y_bond"))
    yk = max(0.0, _validate_finite_scalar(y_cash, "y_cash"))
    yd = max(0.0, _validate_finite_scalar(y_stock_div, "y_stock_div"))

    is_array_mode = (
        isinstance(trad_bal, np.ndarray)
        or isinstance(roth_bal, np.ndarray)
        or isinstance(taxable_bal, np.ndarray)
    )

    if not is_array_mode:
        t_val = max(0.0, _validate_finite_scalar(float(trad_bal), "trad_bal"))
        r_val = max(0.0, _validate_finite_scalar(float(roth_bal), "roth_bal"))
        c_val = max(0.0, _validate_finite_scalar(float(taxable_bal), "taxable_bal"))
        w_tot = t_val + r_val + c_val

        if norm_mode == ASSET_LOCATION_MODE_UNIFORM:
            s_trad, b_trad, k_trad = ws * t_val, wb * t_val, wk * t_val
            s_roth, b_roth, k_roth = ws * r_val, wb * r_val, wk * r_val
            s_tax, b_tax, k_tax = ws * c_val, wb * c_val, wk * c_val
        else:
            k_tot = wk * w_tot
            b_tot = wb * w_tot

            k_tax = min(c_val, k_tot)
            k_trad = min(t_val, max(0.0, k_tot - k_tax))
            k_roth = min(r_val, max(0.0, k_tot - k_tax - k_trad))

            rem_t = max(0.0, t_val - k_trad)
            rem_c = max(0.0, c_val - k_tax)
            rem_r = max(0.0, r_val - k_roth)

            b_trad = min(rem_t, b_tot)
            b_tax = min(rem_c, max(0.0, b_tot - b_trad))
            b_roth = min(rem_r, max(0.0, b_tot - b_trad - b_tax))

            s_roth = max(0.0, rem_r - b_roth)
            s_tax = max(0.0, rem_c - b_tax)
            s_trad = max(0.0, rem_t - b_trad)

        gain_trad = s_trad * r_s + b_trad * r_b + k_trad * r_k
        gain_roth = s_roth * r_s + b_roth * r_b + k_roth * r_k
        gain_tax = s_tax * r_s + b_tax * r_b + k_tax * r_k

        t_grown = max(0.0, t_val + gain_trad)
        r_grown = max(0.0, r_val + gain_roth)
        c_grown = max(0.0, c_val + gain_tax)

        r_t_eff = (gain_trad / t_val) if t_val > 0.0 else r_port_eff
        r_r_eff = (gain_roth / r_val) if r_val > 0.0 else r_port_eff
        r_c_eff = (gain_tax / c_val) if c_val > 0.0 else r_port_eff

        ord_int = b_tax * yb + k_tax * yk
        qual_div = s_tax * yd

        return HouseholdAssetLocationResult(
            trad_stock=s_trad,
            trad_bond=b_trad,
            trad_cash=k_trad,
            roth_stock=s_roth,
            roth_bond=b_roth,
            roth_cash=k_roth,
            taxable_stock=s_tax,
            taxable_bond=b_tax,
            taxable_cash=k_tax,
            trad_grown=t_grown,
            roth_grown=r_grown,
            taxable_grown=c_grown,
            r_trad_eff=r_t_eff,
            r_roth_eff=r_r_eff,
            r_taxable_eff=r_c_eff,
            r_stock_eff=r_s,
            r_bond_eff=r_b,
            r_cash_eff=r_k,
            r_portfolio_eff=r_port_eff,
            taxable_ordinary_interest=ord_int,
            taxable_qualified_dividends=qual_div,
        )

    t_b, r_b_arr, c_b = np.broadcast_arrays(
        np.asarray(trad_bal, dtype=np.float64),
        np.asarray(roth_bal, dtype=np.float64),
        np.asarray(taxable_bal, dtype=np.float64),
    )
    if not (np.all(np.isfinite(t_b)) and np.all(np.isfinite(r_b_arr)) and np.all(np.isfinite(c_b))):
        raise ValueError("Bucket balance arrays passed to allocate_household_sleeves_across_buckets must be finite.")

    t_arr = np.maximum(0.0, t_b)
    r_arr = np.maximum(0.0, r_b_arr)
    c_arr = np.maximum(0.0, c_b)
    w_arr = t_arr + r_arr + c_arr

    if norm_mode == ASSET_LOCATION_MODE_UNIFORM:
        s_trad_a, b_trad_a, k_trad_a = ws * t_arr, wb * t_arr, wk * t_arr
        s_roth_a, b_roth_a, k_roth_a = ws * r_arr, wb * r_arr, wk * r_arr
        s_tax_a, b_tax_a, k_tax_a = ws * c_arr, wb * c_arr, wk * c_arr
    else:
        k_tot_a = wk * w_arr
        b_tot_a = wb * w_arr

        k_tax_a = np.minimum(c_arr, k_tot_a)
        k_trad_a = np.minimum(t_arr, np.maximum(0.0, k_tot_a - k_tax_a))
        k_roth_a = np.minimum(r_arr, np.maximum(0.0, k_tot_a - k_tax_a - k_trad_a))

        rem_t_a = np.maximum(0.0, t_arr - k_trad_a)
        rem_c_a = np.maximum(0.0, c_arr - k_tax_a)
        rem_r_a = np.maximum(0.0, r_arr - k_roth_a)

        b_trad_a = np.minimum(rem_t_a, b_tot_a)
        b_tax_a = np.minimum(rem_c_a, np.maximum(0.0, b_tot_a - b_trad_a))
        b_roth_a = np.minimum(rem_r_a, np.maximum(0.0, b_tot_a - b_trad_a - b_tax_a))

        s_roth_a = np.maximum(0.0, rem_r_a - b_roth_a)
        s_tax_a = np.maximum(0.0, rem_c_a - b_tax_a)
        s_trad_a = np.maximum(0.0, rem_t_a - b_trad_a)

    gain_trad_a = s_trad_a * r_s + b_trad_a * r_b + k_trad_a * r_k
    gain_roth_a = s_roth_a * r_s + b_roth_a * r_b + k_roth_a * r_k
    gain_tax_a = s_tax_a * r_s + b_tax_a * r_b + k_tax_a * r_k

    t_grown_a = np.maximum(0.0, t_arr + gain_trad_a)
    r_grown_a = np.maximum(0.0, r_arr + gain_roth_a)
    c_grown_a = np.maximum(0.0, c_arr + gain_tax_a)

    r_t_eff_a = np.full(t_arr.shape, r_port_eff, dtype=np.float64)
    r_r_eff_a = np.full(r_arr.shape, r_port_eff, dtype=np.float64)
    r_c_eff_a = np.full(c_arr.shape, r_port_eff, dtype=np.float64)
    np.divide(gain_trad_a, t_arr, out=r_t_eff_a, where=(t_arr > 0.0))
    np.divide(gain_roth_a, r_arr, out=r_r_eff_a, where=(r_arr > 0.0))
    np.divide(gain_tax_a, c_arr, out=r_c_eff_a, where=(c_arr > 0.0))

    ord_int_a = b_tax_a * yb + k_tax_a * yk
    qual_div_a = s_tax_a * yd

    return HouseholdAssetLocationResult(
        trad_stock=s_trad_a,
        trad_bond=b_trad_a,
        trad_cash=k_trad_a,
        roth_stock=s_roth_a,
        roth_bond=b_roth_a,
        roth_cash=k_roth_a,
        taxable_stock=s_tax_a,
        taxable_bond=b_tax_a,
        taxable_cash=k_tax_a,
        trad_grown=t_grown_a,
        roth_grown=r_grown_a,
        taxable_grown=c_grown_a,
        r_trad_eff=r_t_eff_a,
        r_roth_eff=r_r_eff_a,
        r_taxable_eff=r_c_eff_a,
        r_stock_eff=r_s,
        r_bond_eff=r_b,
        r_cash_eff=r_k,
        r_portfolio_eff=r_port_eff,
        taxable_ordinary_interest=ord_int_a,
        taxable_qualified_dividends=qual_div_a,
    )
