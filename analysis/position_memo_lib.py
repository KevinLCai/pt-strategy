"""Position memo helpers: returns bridge, stress register, capacity ladder.

Use after a market has cleared (or been explicitly rejected for contrast) in
`01b_qualifying.ipynb`. Keeps the memo notebooks thin.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from underwriting_lib import (
    PASS_MAX_BOOK_SHARE,
    TBILL_APY,
    UnderwriteResult,
)


def returns_bridge(result: UnderwriteResult, *, tbill_apy: float = TBILL_APY) -> pd.DataFrame:
    """Explain expected APR net of costs from the live underwrite quotes."""
    s = result.snapshot
    locked = result.locked_return
    size = result.recommended_size_usd
    row = None
    if size is not None and not locked.empty:
        hit = locked.loc[(locked["size_usd"] == size) & locked["ok"]]
        if not hit.empty:
            row = hit.iloc[0]

    implied = float(s.get("implied_apy") or 0)
    underlying = float(s.get("underlying_apy") or 0)
    gap = float(s.get("gap") or 0)
    days = float(s.get("days_to_maturity") or 0)
    # Prefer cash fill Net APR; SDK effectiveApy is a cross-check only.
    cash = None
    if row is not None and row.get("fixed_apy_formula") is not None:
        cash = float(row["fixed_apy_formula"])
    elif row is not None and row.get("pt_out") is not None and size and days > 0:
        pt_out = float(row["pt_out"])
        if pt_out > 0:
            cash = (pt_out / float(size)) ** (365.0 / days) - 1.0
    sdk_eff = float(row["effective_apy"]) if row is not None and row.get("effective_apy") is not None else None
    entry_impact = float(row["price_impact"]) if row is not None and row.get("price_impact") is not None else None
    entry_fee = float(row["fee_usd"]) if row is not None and row.get("fee_usd") is not None else None

    # Hold-to-maturity: PT → par; entry fees/impact already in worse PT_out → cash Net APR.
    # Early-exit path: add exit impact at the same size if we have a USDC/underlying quote.
    exit_quotes = result.exit_path.get("exit_quotes")
    exit_impact = None
    exit_token = None
    if (
        size is not None
        and isinstance(exit_quotes, pd.DataFrame)
        and not exit_quotes.empty
    ):
        eh = exit_quotes.loc[(exit_quotes["size_usd"] == size) & exit_quotes["ok"]]
        if not eh.empty:
            exit_impact = float(eh.iloc[0]["price_impact"])
            exit_token = eh.iloc[0].get("exit_token")

    # Rough net if forced to exit now: cash Net APR is hold-to-mat; early exit
    # burns exit impact amortized over remaining tenor (order-of-magnitude, not accounting).
    early_exit_drag = None
    if exit_impact is not None and days > 0:
        early_exit_drag = abs(exit_impact) * (365.0 / days)

    net_hold = cash
    net_vs_tbill = (cash - tbill_apy) if cash is not None else None
    net_vs_underlying = (cash - underlying) if cash is not None else None

    rows = [
        {"component": "underlying_spot_apy", "value": underlying, "note": "Issuer yield if you just held the YB stable"},
        {"component": "implied_pt_apy", "value": implied, "note": "Pendle fixed rate before size impact"},
        {"component": "gap_gross", "value": gap, "note": "implied − underlying (what the screen targets)"},
        {
            "component": "entry_price_impact",
            "value": entry_impact,
            "note": f"Convert quote impact at ${size:,.0f}" if size else "n/a",
        },
        {
            "component": "entry_fee_usd",
            "value": entry_fee,
            "note": "USD fee estimate from Pendle convert route",
        },
        {
            "component": "expected_apr_hold_to_maturity",
            "value": net_hold,
            "note": "Cash Net APR: (PT_out/USDC_in)^(365/d)-1",
        },
        {
            "component": "pendle_effective_apy_sdk",
            "value": sdk_eff,
            "note": "Convert effectiveApy — cross-check only; may disagree with cash Net APR",
        },
        {
            "component": "vs_tbill",
            "value": net_vs_tbill,
            "note": f"Spread vs {tbill_apy*100:.1f}% cash benchmark",
        },
        {
            "component": "vs_underlying",
            "value": net_vs_underlying,
            "note": "Why own PT instead of the yield-bearing stable",
        },
        {
            "component": "exit_price_impact_now",
            "value": exit_impact,
            "note": f"Live unwind via {exit_token}" if exit_token else "no exit quote",
        },
        {
            "component": "early_exit_drag_annualised",
            "value": early_exit_drag,
            "note": "Rough: |exit impact| × 365/days — stress if you cannot hold",
        },
        {
            "component": "days_to_maturity",
            "value": days / 365.0 if days else None,
            "note": f"{days:.1f} days remaining" if days else "n/a",
        },
    ]
    return pd.DataFrame(rows)


def risk_register(result: UnderwriteResult) -> pd.DataFrame:
    """Structured risk list: what breaks, how the trade behaves, how you manage it."""
    s = result.snapshot
    name = result.name
    days = float(s.get("days_to_maturity") or 0)
    share = result.credit.get("pendle_share_of_supply")
    exit_score = None
    if not result.underwriting_checks.empty:
        hit = result.underwriting_checks.loc[
            result.underwriting_checks["check"] == "exit_path"
        ]
        if not hit.empty:
            exit_score = hit.iloc[0]["status"]

    rows = [
        {
            "risk": "Credit / NAV loss on underlying",
            "what_goes_wrong": (
                f"{name} yield comes from issuer credit. Defaults or reserve failure "
                "cut NAV; PT still redeems into a worse underlying at maturity."
            ),
            "stress_behaviour": (
                "Gap may widen (forced sellers) while you are long credit. "
                "Holding to maturity does not eliminate principal impairment."
            ),
            "management": (
                "Size off conviction and book cap; monitor issuer disclosures / DEX–NAV; "
                "pre-define kill criteria (e.g. DEX vs NAV dislocation, gated redeem)."
            ),
            "severity": result.key_risk or "issuer credit",
        },
        {
            "risk": "Exit / liquidity shock",
            "what_goes_wrong": (
                "Need to unwind before maturity into a thin Pendle pool and/or thin secondary DEX; "
                "protocol redeem may be queued or delayed."
            ),
            "stress_behaviour": (
                "PT discount blows out; exit impact >> entry. If only underlying exit works, "
                "dollar liquidity still depends on issuer rails or secondary pools."
            ),
            "management": (
                f"Trade only sizes with <1% quoted exit impact (status now: {exit_score}); "
                "ladder exits; never assume instant USDC if convert fails."
            ),
            "severity": "pool depth + redeem design",
        },
        {
            "risk": "Points / premium compression",
            "what_goes_wrong": (
                "Points season ends, multiplier cuts, or narrative fades; implied APY falls toward underlying."
            ),
            "stress_behaviour": (
                "Mark-to-market loss on PT if you exit early; hold-to-maturity still earns the locked fixed rate "
                "you actually bought (effective APY), unless credit fails."
            ),
            "management": (
                "Underwrite as credit+liquidity trade first; treat points as upside. "
                "Prefer seasons that outlast maturity."
            ),
            "severity": (s.get("points_summary") or "points programme"),
        },
        {
            "risk": "Concentration / crowded Pendle float",
            "what_goes_wrong": (
                "Pendle holders are a large share of supply; correlated exits hit the same pool."
            ),
            "stress_behaviour": (
                f"Pendle share now={None if share is None else f'{share*100:.1f}%'}. "
                "Gap and impact move together on redemption days / narrative shocks."
            ),
            "management": "Hard-flag >30–40% Pendle share; cut size; avoid adding into crowded names.",
            "severity": "pendle_share_of_supply",
        },
        {
            "risk": "Tenor / time decay of costs",
            "what_goes_wrong": (
                f"Only ~{days:.0f} days left; entry+exit costs eat a large share of remaining premium if you churn."
            ),
            "stress_behaviour": "Short tenor amplifies any forced unwind; hold-to-mat path is the base case.",
            "management": "Prefer 60d+ when possible; if <60d, require cleaner USDC exit and smaller size.",
            "severity": f"{days:.1f} days",
        },
        {
            "risk": "Smart contract / admin",
            "what_goes_wrong": "Bug, hostile upgrade, oracle/admin action, pause, or fee change on issuer or Pendle path.",
            "stress_behaviour": "Can strand funds or change redeem rules faster than you can exit.",
            "management": "Require audits/timelock/multisig notes in overlay; size as DeFi operational risk.",
            "severity": "contract_risk overlay",
        },
    ]
    return pd.DataFrame(rows)


def capacity_ladder(
    result: UnderwriteResult,
    *,
    book_nav_usd: float | None = None,
) -> pd.DataFrame:
    """How much capital the trade can run and what binds first."""
    s = result.snapshot
    liq = float(s.get("pool_liquidity_usd") or 0)
    book = book_nav_usd
    book_cap = book * PASS_MAX_BOOK_SHARE if book else None

    locked = result.locked_return.copy() if not result.locked_return.empty else pd.DataFrame()
    exits = result.exit_path.get("exit_quotes")
    if not isinstance(exits, pd.DataFrame):
        exits = pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for size in (100_000, 250_000, 500_000, 1_000_000):
        entry = None
        exit_row = None
        if not locked.empty:
            h = locked.loc[locked["size_usd"] == size]
            if h.empty and size > 500_000:
                # extrapolate note only — we did not quote $1m
                entry = None
            elif not h.empty:
                entry = h.iloc[0]
        if not exits.empty:
            h = exits.loc[exits["size_usd"] == size]
            if not h.empty:
                exit_row = h.iloc[0]

        entry_ok = bool(entry is not None and entry.get("ok") and abs(float(entry["price_impact"])) <= 0.01)
        exit_ok = bool(
            exit_row is not None
            and exit_row.get("ok")
            and abs(float(exit_row["price_impact"])) <= 0.01
            and exit_row.get("exit_token") == "USDC"
        )
        book_ok = book_cap is None or size <= book_cap

        binders = []
        if not entry_ok:
            binders.append("entry impact/quote")
        if not exit_ok:
            binders.append("exit impact/USDC route")
        if book is not None and not book_ok:
            binders.append(f"book cap ({PASS_MAX_BOOK_SHARE:.0%} of book)")

        rows.append(
            {
                "size_usd": size,
                "entry_ok_<1pct": entry_ok,
                "entry_impact": None if entry is None or not entry.get("ok") else float(entry["price_impact"]),
                "net_apr": (
                    None
                    if entry is None or not entry.get("ok")
                    else float(
                        entry["fixed_apy_formula"]
                        if entry.get("fixed_apy_formula") is not None
                        else entry["effective_apy"]
                    )
                    if (
                        entry.get("fixed_apy_formula") is not None
                        or entry.get("effective_apy") is not None
                    )
                    else None
                ),
                "exit_ok_usdc_<1pct": exit_ok,
                "exit_impact": None
                if exit_row is None or not exit_row.get("ok")
                else float(exit_row["price_impact"]),
                "exit_token": None if exit_row is None else exit_row.get("exit_token"),
                "pool_share": (size / liq) if liq else None,
                "within_book_cap": book_ok if book is not None else None,
                "runnable": entry_ok and exit_ok and book_ok,
                "binds": ", ".join(binders) if binders else "none",
            }
        )

    # Summary caps row
    max_runnable = None
    runnable = [r["size_usd"] for r in rows if r["runnable"]]
    if runnable:
        max_runnable = max(runnable)

    meta = {
        "pool_liquidity_usd": liq,
        "book_nav_usd": book,
        "book_capacity_usd": book_cap,
        "recommended_size_usd": result.recommended_size_usd,
        "max_runnable_quoted_usd": max_runnable,
        "limiting_factor": None,
    }
    # Infer primary limit
    limits = []
    if book_cap is not None:
        limits.append(("book_25pct", book_cap))
    if max_runnable is not None:
        limits.append(("quoted_slippage", float(max_runnable)))
    if limits:
        meta["limiting_factor"] = min(limits, key=lambda x: x[1])[0]

    return pd.DataFrame(rows), meta


def memo_summary(result: UnderwriteResult, capacity_meta: dict[str, Any]) -> dict[str, Any]:
    bridge = returns_bridge(result)
    hold = bridge.loc[bridge["component"] == "expected_apr_hold_to_maturity", "value"]
    hold_v = None if hold.empty else hold.iloc[0]
    return {
        "market": result.name,
        "protocol": result.protocol,
        "overall_qualification": result.overall,
        "expected_apr_net": hold_v,
        "recommended_size_usd": result.recommended_size_usd,
        "capacity_limit": capacity_meta.get("limiting_factor"),
        "pool_liquidity_usd": capacity_meta.get("pool_liquidity_usd"),
        "max_runnable_quoted_usd": capacity_meta.get("max_runnable_quoted_usd"),
        "key_risk": result.key_risk,
    }
