"""USD.AI / sUSDai credit helpers for notebook 04b.

Loan book: the public dashboard API behind https://app.usd.ai/loans?tab=explore.
On-chain anchors: `susdai.fetch_onchain`. A failed live pull falls back to the
latest cache and says so; nothing is filled in silently.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from glob import glob
from typing import Any

import pandas as pd
import requests

from susdai import (
    BASE_SIZE_USD,
    CACHE_DIR,
    EXPIRY_UTC,
    REPO_ROOT,
    cache_write,
    cache_write_csv,
    fetch_market_snapshot,
    fetch_onchain,
)

APP_URL = "https://app.usd.ai/loans?tab=explore"
URLS = {
    "tvl": "https://api.usd.ai/usdai/dashboard/tvl",
    "current_apy": "https://api.usd.ai/usdai/dashboard/current-apy",
    "expected_apy": "https://api.usd.ai/usdai/dashboard/expected-apy",
}
STAGE_BUCKET = {1: "Term sheet", 2: "Escrowed", 3: "Stage 3", 4: "Active"}
OFFTAKE = {0: "none", 1: "partial", 2: "full"}
WEI = 10**18
DOLLAR_TOL = 5.0
APY_TOL = 0.05
BLACKWELL = {"B200", "B300", "DGX B300"}


@dataclass
class Sourced:
    data: Any
    fetched_at: str
    live: bool
    note: str | None = None


# ---------------------------------------------------------------------------
# Pulls
# ---------------------------------------------------------------------------

def _get_json(sess: requests.Session, url: str) -> Any:
    last: Any = None
    for attempt in range(6):
        try:
            resp = sess.get(url, timeout=60)
        except requests.RequestException as exc:
            last = exc
            continue
        if resp.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            last = f"429 from {url}"
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"{url} returned {resp.status_code}: {resp.text[:300]}")
        return resp.json()
    raise RuntimeError(f"{url} failed after retries: {last}")


def _need(obj: Any, *path: str) -> Any:
    cur = obj
    walked = []
    for key in path:
        walked.append(key)
        if not isinstance(cur, dict) or key not in cur:
            raise RuntimeError(f"missing {'.'.join(walked)}")
        cur = cur[key]
    return cur


def _wei(raw: Any, label: str) -> float:
    if raw in (None, ""):
        raise RuntimeError(f"missing amount for {label}")
    return int(str(raw)) / WEI


def _read_cache(name: str) -> dict:
    path = CACHE_DIR / f"{name}_latest.json"
    if not path.exists():
        raise RuntimeError(f"no cache at {path}")
    return json.loads(path.read_text())


def _pull_dashboard() -> dict:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "pt-strategy-diligence", "Accept": "application/json"})
    payload = {k: _get_json(sess, url) for k, url in URLS.items()}
    cache_write("usdai_loan_book", payload, meta={"app": APP_URL, "sources": URLS})
    return payload


def _hardware_parts(deal: dict, usd: float) -> list[tuple[str, float]]:
    hw = deal.get("hardware") or []
    if not hw:
        return [(f"{deal.get('name')} (hardware not listed)", usd)]
    weights = [item.get("percentage") for item in hw]
    if all(w is not None for w in weights) and sum(float(w) for w in weights) > 0:
        total = sum(float(w) for w in weights)
        return [(item.get("name") or "unnamed", usd * float(item["percentage"]) / total) for item in hw]
    return [(item.get("name") or "unnamed", usd / len(hw)) for item in hw]


def _parse_book(payload: dict) -> dict:
    tvl = payload["tvl"]
    apy = payload["current_apy"]
    expected = _need(payload["expected_apy"], "result")
    deals = _need(expected, "detailedDeals")
    breakdown = _need(expected, "breakdown")
    if not isinstance(deals, list) or not deals:
        raise RuntimeError("expected-apy returned no detailedDeals")

    headline = float(_need(apy, "result"))
    split = _need(apy, "grossApyByBucket")
    if abs(sum(float(split[k]) for k in ("stablecoins", "active", "escrowed")) - headline) > APY_TOL:
        raise RuntimeError("current-apy split does not add to the headline")

    rows = []
    for deal in deals:
        stage = int(_need(deal, "stage"))
        label = f"{deal.get('name')} / {deal.get('documentId')}"
        original = _wei(_need(deal, "amount"), label)
        outstanding = _wei(_need(deal, "remainingAmount"), label) if stage == 4 else original
        rows.append(
            {
                "name": str(deal.get("name")),
                "group": deal.get("group") or None,
                "stage": stage,
                "bucket": STAGE_BUCKET.get(stage, f"stage {stage}"),
                "borrower": deal.get("borrower"),
                "location": deal.get("locationName") or "unspecified",
                "offtake": OFFTAKE.get(deal.get("offTake"), "unset"),
                "apr": float(_need(deal, "apr")),
                "term_days": float(deal["term"]) / 86400 if deal.get("term") is not None else None,
                "original": original,
                "exposure": outstanding,
                "hardware_parts": _hardware_parts(deal, outstanding),
            }
        )
    tape = pd.DataFrame(rows)

    sums = tape.groupby("stage")["exposure"].sum()
    checks = {
        4: float(_need(breakdown, "active", "amount")),
        2: float(_need(breakdown, "escrowed", "amount")),
        1: float(_need(breakdown, "termSheetExecuted", "amount")),
    }
    bad = [
        f"stage {s}: tape {sums.get(s, 0.0):,.0f} vs dashboard {v:,.0f}"
        for s, v in checks.items()
        if abs(sums.get(s, 0.0) - v) > DOLLAR_TOL
    ]
    if bad:
        raise RuntimeError("deal tape does not match the dashboard breakdown: " + "; ".join(bad))

    pyusd = _need(expected, "pyusd")
    return {
        "tape": tape,
        "tvl": float(_need(tvl, "tvl")),
        "usdai_tvl": float(_need(tvl, "usdaiTvl")),
        "susdai_tvl": float(_need(tvl, "sUsdaiTvl")),
        "stablecoin_reserves": float(_need(tvl, "stablecoinReserves")),
        "loans_reserves": float(_need(tvl, "loansReserves")),
        "tvl_updated": tvl.get("updatedAt"),
        "pyusd": float(_need(pyusd, "amount")),
        "pyusd_apy": float(_need(pyusd, "apy")),
        "net_apy": headline,
        "apy_split": {k: float(split[k]) for k in ("stablecoins", "active", "escrowed")},
        "projected_apy": float(_need(expected, "projectedApy")),
        "active_count": int(_need(breakdown, "active", "count")),
    }


def loan_book() -> Sourced:
    try:
        payload = _pull_dashboard()
        book = _parse_book(payload)
        live, note = True, None
        fetched = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception as exc:  # noqa: BLE001
        cached = _read_cache("usdai_loan_book")
        book = _parse_book(cached["data"])
        live, note = False, f"live pull failed ({str(exc)[:160]}); using cache from {cached['fetched_at_utc']}"
        fetched = cached["fetched_at_utc"]
    cache_write_csv("usdai_deals", book["tape"].drop(columns=["hardware_parts"]))
    return Sourced(book, fetched, live, note)


def onchain() -> Sourced:
    res = fetch_onchain()
    if res.ok:
        return Sourced(res.data, res.fetched_at, True)
    cached = _read_cache("onchain")
    return Sourced(
        cached["data"],
        cached["fetched_at_utc"],
        False,
        f"on-chain pull failed ({str(res.error)[:160]}); using cache from {cached['fetched_at_utc']}",
    )


def pt_mark() -> Sourced:
    res = fetch_market_snapshot()
    if res.ok:
        return Sourced(res.data, res.fetched_at, True)
    cached = _read_cache("pendle_market_snapshot")
    return Sourced(
        cached["data"],
        cached["fetched_at_utc"],
        False,
        f"Pendle snapshot failed ({str(res.error)[:160]}); using cache from {cached['fetched_at_utc']}",
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _m(x: float) -> str:
    return f"${x / 1e6:,.1f}m"


def _usd(x: float) -> str:
    return f"−${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def _p(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def _vault(chain: dict) -> dict:
    if "vault" not in chain:
        raise RuntimeError("on-chain data has no vault breakdown; re-run susdai.fetch_onchain")
    return chain["vault"]


PYUSD = "0x46850aD61C2B7d64d08c9C754F45254596696984"
ARBISCAN_PYUSD_HELD = f"https://arbiscan.io/token/{PYUSD}?a=0x0a1a1a107e45b7ced86833863f482bc5f4ed82ef"
ARBISCAN_VAULT = "https://arbiscan.io/address/0x0b2b2b2076d95dda7817e785989fe353fe955ef9#readProxyContract"


def _vault_word(sel: str, word: int = 0) -> float:
    from susdai import SUSDAI, _eth_call

    raw = _eth_call(SUSDAI, sel)[2:]
    return int(raw[64 * word : 64 * (word + 1)], 16) / 1e18


def _balance_of(token: str, holder: str, decimals: int) -> float:
    from susdai import _dec, _eth_call

    return _dec(_eth_call(token, "0x70a08231" + holder[2:].lower().zfill(64))) / 10**decimals


def reserves_check(book: dict) -> pd.DataFrame:
    """Reserve stack as shown on app.usd.ai/reserves, each line checked against Arbitrum."""
    from susdai import SUSDAI, USDAI

    tape = book["tape"]
    tvl = book["tvl"]
    lines = [
        (
            "PYUSD reserve",
            book["stablecoin_reserves"],
            "PYUSD.balanceOf(USDai contract)",
            _balance_of(PYUSD, USDAI, 6),
        ),
        (
            "Active GPU loans",
            tape.loc[tape.stage == 4, "exposure"].sum(),
            "sUSDai.loanRouterBalances()[0]",
            _vault_word("0x66518b81", 0),
        ),
        (
            "Funds escrowed",
            tape.loc[tape.stage == 2, "exposure"].sum(),
            "sUSDai.depositTimelockBalance()",
            _vault_word("0x37d0a739"),
        ),
    ]
    rows = [
        {
            "Line": name,
            "Frontend (USD)": f"${front:,.0f}",
            "Share of TVL": _p(front / tvl, 1),
            "Read from Arbitrum": how,
            "On-chain (USD)": f"${chain:,.0f}",
            "Difference": _usd(chain - front),
        }
        for name, front, how, chain in lines
    ]
    front_sum = sum(x[1] for x in lines)
    chain_sum = sum(x[3] for x in lines)
    claimable = _vault_word("0x927c9b01")
    rows.append(
        {
            "Line": "Total (protocol TVL)",
            "Frontend (USD)": f"${tvl:,.0f}",
            "Share of TVL": "100%",
            "Read from Arbitrum": "sum of the three lines + claimable yield",
            "On-chain (USD)": f"${chain_sum + claimable:,.0f}",
            "Difference": _usd(chain_sum + claimable - tvl),
        }
    )
    out = pd.DataFrame(rows)
    out.attrs.update(
        claimable=claimable,
        residual=tvl - chain_sum - claimable,
        front_sum=front_sum,
    )
    return out


def usdai_backing(book: dict, chain: dict) -> pd.DataFrame:
    """Where the PYUSD reserve sits: it backs every USDai, staked or not."""
    from susdai import SUSDAI, USDAI

    pyusd = _balance_of(PYUSD, USDAI, 6)
    supply = chain["usdai_total_supply_arbitrum"]
    staked = _balance_of(USDAI, SUSDAI, 18)
    rows = [
        ("PYUSD held by the USDai contract", pyusd, "PYUSD.balanceOf(USDai contract)"),
        ("USDai supply on Arbitrum", supply, "USDai.totalSupply()"),
        ("  of which staked in sUSDai (held by the vault)", staked, "USDai.balanceOf(sUSDai vault)"),
        ("  of which unstaked", supply - staked, "supply minus staked"),
    ]
    return pd.DataFrame(
        [{"Item": a, "USD": _m(b), "Share of PYUSD reserve": _p(b / pyusd), "Read from": c} for a, b, c in rows]
    )


def share_table(chain: dict) -> pd.DataFrame:
    v = _vault(chain)
    dep, red = v["deposit_share_price"], v["redemption_share_price"]
    total = chain["susdai_total_shares"]
    next_cycle = pd.Timestamp(int(v["redemption_timestamp"]), unit="s", tz="UTC")
    rows = [
        ("sUSDai shares, all chains", f"{total / 1e6:,.1f}m", "totalShares()"),
        ("  on Arbitrum", f"{chain['susdai_total_supply'] / 1e6:,.1f}m", "totalSupply()"),
        ("  bridged to other chains", f"{chain['susdai_bridged_supply'] / 1e6:,.1f}m", "bridgedSupply()"),
        ("Deposit price (USDai per share)", f"{dep:.4f}", "depositSharePrice() = convertToAssets(1)"),
        ("Redemption price (USDai per share)", f"{red:.4f} ({(red / dep - 1) * 1e4:+.0f} bp vs deposit)", "redemptionSharePrice()"),
        ("Next redemption cycle", next_cycle.strftime("%d %b %Y %H:%M UTC"), "redemptionTimestamp()"),
        ("USDai set aside for redemptions", _m(v["balances"][1]), "balances()[1]"),
        ("Held by Pendle SY", f"{chain['sy_susdai_balance'] / 1e6:,.1f}m ({_p(chain['pendle_share_of_supply'])} of all shares)", "SY balanceOf / totalShares()"),
        ("USDai supply on Arbitrum", _m(chain["usdai_total_supply_arbitrum"]), "USDai totalSupply()"),
    ]
    return pd.DataFrame(rows, columns=["Item", "Value", "On-chain source"])


def collapse_active(tape: pd.DataFrame) -> pd.DataFrame:
    active = tape[tape.stage == 4].copy()
    active["key"] = active["group"].fillna(active["name"])
    out = active.groupby("key").agg(
        location=("location", lambda s: ", ".join(dict.fromkeys(s))),
        offtake=("offtake", lambda s: s.iloc[0] if s.nunique() == 1 else "mixed"),
        outstanding=("exposure", "sum"),
        original=("original", "sum"),
        borrowers=("borrower", "nunique"),
        term_days=("term_days", "max"),
    )
    w = active.assign(aw=active.apr * active.exposure).groupby("key")[["aw", "exposure"]].sum()
    out["apr"] = w.aw / w.exposure
    return out.sort_values("outstanding", ascending=False).reset_index().rename(columns={"key": "loan"})


def concentration(book: dict, chain: dict) -> dict:
    tape = book["tape"]
    active = tape[tape.stage == 4]
    total = active.exposure.sum()
    assets = chain["total_assets_usdai"]
    loans = collapse_active(tape)

    hw: dict[str, float] = defaultdict(float)
    for parts in active.hardware_parts:
        for name, usd in parts:
            hw[name] += usd
    hw_df = (
        pd.Series(hw).sort_values(ascending=False).rename("usd").to_frame()
        .assign(share=lambda d: d.usd / total).reset_index(names="hardware")
    )
    blackwell = sum(v for k, v in hw.items() if k in BLACKWELL)

    off = active.groupby("offtake").exposure.sum().sort_values(ascending=False)
    loc = active.groupby("location").exposure.sum().sort_values(ascending=False)

    top = loans.head(8).assign(
        share_active=lambda d: d.outstanding / total,
        share_assets=lambda d: d.outstanding / assets,
    )
    loans_tbl = pd.DataFrame(
        {
            "Loan": top.loan,
            "Location": top.location,
            "Outstanding": top.outstanding.map(_m),
            "% of active book": top.share_active.map(_p),
            "% of sUSDai assets": top.share_assets.map(_p),
            "Borrower APR": top.apr.map(lambda x: f"{x:.2f}%"),
            "Offtake": top.offtake,
            "Term (days)": top.term_days.map(lambda x: "—" if pd.isna(x) else f"{x:,.0f}"),
        }
    )
    summary = pd.DataFrame(
        [
            ("Active loans (dashboard count)", f"{book['active_count']}"),
            ("Active outstanding", _m(total)),
            ("Largest loan, share of active book", _p(loans.outstanding.iloc[0] / total)),
            ("Top 3 loans, share of active book", _p(loans.outstanding.head(3).sum() / total)),
            ("Top 5 loans, share of active book", _p(loans.outstanding.head(5).sum() / total)),
            ("Blackwell (B200 / B300 / DGX B300), share of active", _p(blackwell / total)),
            ("Offtake full / none, share of active", f"{_p(off.get('full', 0) / total)} / {_p(off.get('none', 0) / total)}"),
            ("Largest location, share of active", f"{loc.index[0]} {_p(loc.iloc[0] / total)}"),
            ("Weighted borrower APR", f"{(active.apr * active.exposure).sum() / total:.2f}%"),
            ("Loan term range (days)", f"{active.term_days.min():,.0f}–{active.term_days.max():,.0f}"),
        ],
        columns=["Measure", "Value"],
    )
    return {
        "loans": loans,
        "loans_table": loans_tbl,
        "summary": summary,
        "hardware": hw_df.assign(usd=lambda d: d.usd.map(_m), share=lambda d: d.share.map(_p)),
        "blackwell_usd": blackwell,
        "offtake_none_usd": float(off.get("none", 0.0)),
        "active_total": total,
    }


def pt_position(mark: dict, size_usd: float = BASE_SIZE_USD) -> dict:
    pt_usd = float(mark["pt_usd"])
    pt_count = size_usd / pt_usd
    return {
        "size_usd": size_usd,
        "pt_usd": pt_usd,
        "pt_count": pt_count,
        "breakeven_nav_fall": 1 - size_usd / pt_count,
    }


def stress_grid(conc: dict, chain: dict, pos: dict, lgds=(0.25, 0.5, 1.0)) -> pd.DataFrame:
    loans = conc["loans"]
    assets = chain["total_assets_usdai"]
    scenarios = [
        ("Largest loan defaults", loans.outstanding.iloc[0]),
        ("Top 3 loans default", loans.outstanding.head(3).sum()),
        ("All offtake-none loans default", conc["offtake_none_usd"]),
        ("Whole Blackwell book defaults", conc["blackwell_usd"]),
    ]
    rows = []
    for name, exposure in scenarios:
        for lgd in lgds:
            nav_fall = exposure * lgd / assets
            value = pos["pt_count"] * (1 - nav_fall)
            rows.append(
                {
                    "Scenario": name,
                    "Exposure": _m(exposure),
                    "Loss given default": _p(lgd, 0),
                    "Loss to sUSDai": _m(exposure * lgd),
                    "NAV fall": _p(nav_fall, 2),
                    "PT value at maturity": _usd(value),
                    "P&L on $250k": _usd(value - pos["size_usd"]),
                }
            )
    return pd.DataFrame(rows)


def maturity_liquidity(chain: dict, mark: dict) -> dict:
    nav = chain["nav_per_share"]
    wrapped_usd = chain["sy_susdai_balance"] * nav
    feb_pt = chain["pt_total_supply"]
    idle = chain["idle_usdai_in_vault"]
    quotes = _read_cache("maturity_exit_quotes")
    rows = [
        ("sUSDai wrapped in Pendle SY (all maturities)", _m(wrapped_usd), _p(chain["pendle_share_of_supply"]) + " of sUSDai supply"),
        ("Feb 2027 PT supply (claims redeeming on 25 Feb 2027)", f"{feb_pt / 1e6:,.1f}m PT", "≈ USDai value at maturity"),
        ("USDai held by the sUSDai vault", _m(idle), f"{idle / feb_pt:.1f}× the Feb 2027 PT supply"),
    ]
    q = pd.DataFrame(quotes["data"])
    q = q.assign(
        Size=q.size_usd.map(lambda x: f"${x:,.0f}"),
        **{
            "Kyber USDC out": q.kyber_usdc_out.map(lambda x: "—" if pd.isna(x) else f"${x:,.0f}"),
            "Cost vs size": q.best_cost_vs_size.map(lambda x: "—" if pd.isna(x) else f"{-1e4 * x:.1f} bp"),
        },
    )[["Size", "Kyber USDC out", "Cost vs size"]]
    return {
        "table": pd.DataFrame(rows, columns=["Item", "Value", "Note"]),
        "dex_quotes": q,
        "dex_fetched": quotes["fetched_at_utc"],
        "wrapped_usd": wrapped_usd,
        "feb_pt": feb_pt,
        "idle": idle,
    }


def nav_track_record() -> pd.DataFrame:
    rows = []
    for path in sorted(glob(str(REPO_ROOT / "data" / "backtest" / "susdai_hist_*_latest.csv"))):
        d = pd.read_csv(path)
        rows.append(
            {
                "PT maturity": str(d["expiry"].iloc[0]),
                "From": str(d["timestamp"].min())[:10],
                "To": str(d["timestamp"].max())[:10],
                "Days": len(d),
                "Min underlying APY": f"{100 * d.underlyingApy.min():.2f}%",
                "Days ≤ 0": int((d.underlyingApy <= 0).sum()),
            }
        )
    if not rows:
        raise RuntimeError("no sUSDai history cache under data/backtest; run 03b first")
    return pd.DataFrame(rows)


def days_to_expiry(now: pd.Timestamp | None = None) -> float:
    now = now or pd.Timestamp.now(tz="UTC")
    return (pd.Timestamp(EXPIRY_UTC) - now).total_seconds() / 86400
