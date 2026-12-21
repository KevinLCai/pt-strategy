"""Data pull for notebook 03c — PT basket tapes, performance, credit flags.

Strategy rules are not applied here. Every market stays in the catalog and, if
it is in the tape universe, in the performance table. Credit incidents and
distress screens are columns, not filters.

Tape universe = yield-bearing stablecoins: Pendle category ``stables`` with
``underlyingApy > 0`` (same screen as notebook 01a), plus Usual USD0++.
That is a dollar underlying, so the PT does not need an ETH/BTC hedge.
Bare stables with no spot yield (USDe, USDai) and ETH/BTC assets (ezETH)
stay in the catalog only. A yield-bearing stable that broke (USD0++, xUSD,
sUSDX, sUSDe) stays in the tape.

Daily fields come from Pendle ``/historical-data``. ``ptPrice`` is the PT price
in accounting-asset units (pulls toward 1). ``syPrice`` is the SY's USD price,
which already accrues the underlying yield. Dollar mark = ptPrice × syPrice /
er_index, where er_index compounds the daily ``underlyingApy`` (the SY exchange
rate in asset terms) from the first print. AMM bid proxy ≈ totalSy × syPrice
(SY sitting in the pool), not a limit-order book and not a convert quote.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest_lib import (
    CACHE_DIR,
    PENDLE_BASE,
    cache_write,
    cache_write_csv,
    fetch_markets_all,
    utc_now_iso,
    _session,
)

# Parked for a later loss-minimising book. Not applied to the tape.
BOOK_NAV_USD = 1_000_000.0
PARKED_MAX_BOOK_SHARE = 0.25
PARKED_MIN_PRIOR_MATURITIES = 2

# Same opportunity screen as analysis/01a_live_pt_universe.ipynb.
SCREEN_MIN_DTE = 30.0
SCREEN_MIN_TVL_USD = 1_000_000.0
SCREEN_MIN_GAP = 0.01
SCREEN_MAX_UNDERLYING = 0.15

# Distress screens (flags only).
SY_DRAWDOWN_FLAG = -0.05
SY_LEVEL_FLAG = 0.90
IMPLIED_STRESS = 1.0
PT_PAR_FLAG = 0.97
WATCHLIST_MIN_TVL_MAX = 50_000.0

HIST_DIR = CACHE_DIR / "pt_hist"
SLIM_COLS = (
    "timestamp",
    "impliedApy",
    "underlyingApy",
    "tvl",
    "ptPrice",
    "syPrice",
    "totalPt",
    "totalSy",
    "maxApy",
)

CHAIN_NAMES = {
    1: "Ethereum",
    10: "Optimism",
    56: "BSC",
    143: "Monad",
    146: "Sonic",
    196: "X Layer",
    999: "HyperEVM",
    1329: "Sei",
    5000: "Mantle",
    8453: "Base",
    9745: "Plasma",
    42161: "Arbitrum",
    80094: "Berachain",
    4663: "Appchain",
}

# Sourced episodes that touched Pendle underlyings. Matching tags markets;
# it does not remove them. Dates are the public event window, not a Pendle field.
CREDIT_INCIDENTS: list[dict[str, Any]] = [
    {
        "incident_id": "ezeth-2024-04-24",
        "start": "2024-04-24",
        "end": "2024-04-26",
        "kind": "secondary_depeg",
        "names": ["ezETH"],
        "name_contains": ["ezETH"],
        "protocols": [],
        "summary": (
            "Renzo ezETH traded at a deep secondary discount to ETH after the EigenLayer "
            "airdrop terms (24 Apr 2024). Pendle ezETH pools repriced; this was a wrapper "
            "liquidity break, and redemption claims were not a declared issuer default."
        ),
        "source": "https://chainscorelabs.com/protocol/pendle/incidents-and-security-advisories/lst-and-lrt-depeg-impact-on-pendle-markets",
    },
    {
        "incident_id": "usd0pp-2025-01-09",
        "start": "2025-01-09",
        "end": "2025-01-13",
        "kind": "terms_change",
        "names": ["USD0++"],
        "name_contains": [],
        "protocols": ["Usual"],
        "summary": (
            "Usual cut the early USD0++ redemption floor from about par to $0.87 "
            "(9–10 Jan 2025). PT-USD0++ buyers were left holding a longer bond than the "
            "market had been pricing. USD0 itself stayed T-bill backed."
        ),
        "source": "https://blockworks.com/news/usual-depeg-spurs-defi-instability",
    },
    {
        "incident_id": "usde-venue-2025-10-10",
        "start": "2025-10-10",
        "end": "2025-10-11",
        "kind": "venue_dislocation",
        "names": ["USDe", "sUSDe"],
        "name_contains": [],
        "protocols": [],
        "summary": (
            "USDe printed about $0.65 on Binance for under an hour on 10 Oct 2025 because "
            "that venue's oracle used its own order book. On-chain pools stayed near $0.99 "
            "and redemptions continued. A daily Pendle bar often misses this wick, so the "
            "row is a calendar tag, not automatic proof the PT tape lost principal."
        ),
        "source": "https://gov.ethenafoundation.com/t/usde-analysis-during-the-oct-10th-11th-volatility-event/706",
    },
    {
        "incident_id": "stream-xusd-2025-11-04",
        "start": "2025-11-04",
        "end": "2025-11-07",
        "kind": "solvency",
        "names": ["xUSD"],
        "name_contains": [],
        "protocols": ["Stream"],
        "summary": (
            "Stream Finance halted deposits and withdrawals on 4 Nov 2025 after an external "
            "manager lost about $93m. xUSD traded far below par (about $0.26 within a day)."
        ),
        "source": "https://decrypt.co/347285/stream-finance-stablecoin-plunges-77-protocol-fund-manager-loses-93-million",
    },
    {
        "incident_id": "elixir-deusd-2025-11-06",
        "start": "2025-11-04",
        "end": "2025-11-13",
        "kind": "solvency",
        "names": ["deUSD", "sdeUSD"],
        "name_contains": [],
        "protocols": ["Elixir"],
        "summary": (
            "Elixir sunset deUSD/sdeUSD after Stream failed to repay a large loan that "
            "backed the coin (early Nov 2025). Pendle later distributed a USDC compensation "
            "claim for sdeUSD PT/YT/LP/SY holders; that is not the same as the PT redeeming at par."
        ),
        "source": "https://www.theblock.co/news/markets/2025-11-06-elixir-sunsets-deusd-synthetic-stablecoin-following-stream-finance-unwinding-aims-full-redemptions-377961",
    },
    {
        "incident_id": "usdx-money-2025-11",
        "start": "2025-11-04",
        "end": "2025-11-08",
        "kind": "solvency",
        "names": ["sUSDX", "USDX"],
        "name_contains": [],
        "protocols": ["usdx.money"],
        "summary": (
            "Stable Labs USDX was reported as a knock-on break in the Stream unwind. "
            "Match is protocol usdx.money only — Axis USDx / sUSDx is a different issuer and is not tagged."
        ),
        "source": "https://www.theblock.co/news/markets/2025-11-06-elixir-sunsets-deusd-synthetic-stablecoin-following-stream-finance-unwinding-aims-full-redemptions-377961",
    },
]


def _parse_ts(value: Any) -> pd.Timestamp:
    if value is None or value == "":
        return pd.NaT
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if isinstance(ts, pd.Timestamp):
        return ts
    return pd.NaT


def _addr(value: Any) -> str:
    if isinstance(value, dict):
        raw = value.get("address") or value.get("id") or ""
    else:
        raw = value or ""
    text = str(raw)
    if "-" in text and text.split("-", 1)[0].isdigit():
        text = text.split("-", 1)[1]
    return text.lower()


def load_market_catalog(*, sess=None) -> list[dict]:
    """Active and inactive Pendle markets, deduped by chain + address."""
    seen: set[tuple[Any, str]] = set()
    out: list[dict] = []
    for flag in (True, False):
        page = fetch_markets_all(is_active=flag, sess=sess)
        for m in page:
            key = (m.get("chainId"), _addr(m.get("address")))
            if key in seen or not key[1]:
                continue
            seen.add(key)
            out.append(m)
    cache_write("pt_catalog_raw_n", {"n": len(out)}, meta={"fetched_at_utc": utc_now_iso()})
    return out


def catalog_frame(markets: list[dict], *, now: datetime | None = None) -> pd.DataFrame:
    """One row per market. Nothing is dropped for credit, liquidity, or age."""
    now_ts = pd.Timestamp(now or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    rows: list[dict[str, Any]] = []
    for m in markets:
        details = m.get("details") or {}
        cats = [str(c) for c in (m.get("categoryIds") or [])]
        expiry = _parse_ts(m.get("expiry"))
        listed = _parse_ts(m.get("timestamp"))
        rows.append(
            {
                "chain_id": m.get("chainId"),
                "chain": CHAIN_NAMES.get(m.get("chainId"), str(m.get("chainId"))),
                "name": m.get("name"),
                "protocol": m.get("protocol"),
                "address": _addr(m.get("address")),
                "pt_address": _addr(m.get("pt")),
                "sy_address": _addr(m.get("sy")),
                "underlying_address": _addr(m.get("underlyingAsset") or m.get("underlying")),
                "expiry": expiry,
                "listed_at": listed,
                "category_ids": ",".join(cats),
                "is_stable": "stables" in cats,
                "is_active_flag": m.get("isActive"),
                "expired": bool(pd.notna(expiry) and expiry <= now_ts),
                "implied_apy": details.get("impliedApy"),
                "underlying_apy": details.get("underlyingApy"),
                "liquidity_usd": details.get("liquidity"),
                "total_tvl_usd": details.get("totalTvl"),
                "trading_volume_usd": details.get("tradingVolume"),
                "has_points": bool(m.get("points")),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = _add_prior_counts(df)
    df = mark_yield_bearing(df)
    cache_write_csv("pt_catalog", df)
    return df


def mark_yield_bearing(df: pd.DataFrame) -> pd.DataFrame:
    """Dollar yield-bearing underlyings. No currency hedge at maturity.

    ``stables`` and ``underlyingApy > 0`` matches notebook 01a and drops bare
    USDe / USDai. Usual USD0++ is the same kind of asset but Pendle often
    leaves the ``stables`` tag off, so it is included by name.
    """
    out = df.copy()
    apy = pd.to_numeric(out.get("underlying_apy"), errors="coerce")
    stable = out["is_stable"].fillna(False).astype(bool) if "is_stable" in out.columns else False
    usual_usd0 = out["name"].astype(str).eq("USD0++") & out["protocol"].fillna("").astype(str).str.casefold().eq(
        "usual"
    )
    out["is_yield_bearing_stable"] = (stable & apy.gt(0)) | usual_usd0
    return out


def _add_prior_counts(df: pd.DataFrame) -> pd.DataFrame:
    """How many earlier maturities the same name already had on that chain.

    ``n_prior_expiries`` counts same name+chain with an earlier expiry.
    ``n_prior_matured_before_list`` counts those whose expiry is before this
    market's listing date — closer to "completed credit history" than a
    concurrent season. Neither column is a filter.
    """
    out = df.copy()
    out["n_prior_expiries"] = 0
    out["n_same_name_chain"] = 0
    out["n_prior_matured_before_list"] = 0
    grouped = out.groupby(["name", "chain_id"], dropna=False)
    out["n_same_name_chain"] = grouped["address"].transform("count")
    for (_, _), idx in grouped.groups.items():
        g = out.loc[idx]
        expiries = g["expiry"]
        listed = g["listed_at"]
        prior = []
        matured = []
        for i in g.index:
            exp_i = expiries.loc[i]
            lst_i = listed.loc[i]
            if pd.isna(exp_i):
                prior.append(0)
                matured.append(0)
                continue
            prior.append(int((expiries.notna() & (expiries < exp_i)).sum()))
            cutoff = lst_i if pd.notna(lst_i) else exp_i
            matured.append(int((expiries.notna() & (expiries < cutoff)).sum()))
        out.loc[idx, "n_prior_expiries"] = prior
        out.loc[idx, "n_prior_matured_before_list"] = matured
    return out


def incident_frame() -> pd.DataFrame:
    rows = []
    for inc in CREDIT_INCIDENTS:
        rows.append(
            {
                "incident_id": inc["incident_id"],
                "start": inc["start"],
                "end": inc["end"],
                "kind": inc["kind"],
                "names": ", ".join(inc.get("names") or []),
                "protocols": ", ".join(inc.get("protocols") or []) or "(any)",
                "summary": inc["summary"],
                "source": inc["source"],
            }
        )
    return pd.DataFrame(rows)


def _incident_name_hit(row: pd.Series, inc: dict) -> bool:
    name = str(row.get("name") or "")
    protocol = str(row.get("protocol") or "")
    protocols = inc.get("protocols") or []
    if protocols and protocol.casefold() not in {p.casefold() for p in protocols}:
        return False
    names = inc.get("names") or []
    contains = inc.get("name_contains") or []
    if names or contains:
        exact = name in names if names else False
        fuzzy = any(bit and bit in name for bit in contains)
        if names and contains:
            return exact or fuzzy
        if names:
            return exact
        return fuzzy
    return bool(protocols)


def tag_incidents(catalog: pd.DataFrame) -> pd.DataFrame:
    """Add incident ids whose event window overlaps the market's listed life."""
    out = catalog.copy()
    ids = []
    kinds = []
    matched_ids = []
    for _, row in out.iterrows():
        hit_overlap: list[str] = []
        hit_kinds: list[str] = []
        hit_any: list[str] = []
        listed = row["listed_at"]
        expiry = row["expiry"]
        for inc in CREDIT_INCIDENTS:
            if not _incident_name_hit(row, inc):
                continue
            hit_any.append(inc["incident_id"])
            start = _parse_ts(inc["start"])
            end = _parse_ts(inc["end"]) + pd.Timedelta(days=1)
            life_start = listed if pd.notna(listed) else expiry
            life_end = expiry if pd.notna(expiry) else listed
            if pd.isna(life_start) or pd.isna(life_end):
                continue
            if life_start <= end and life_end >= start:
                hit_overlap.append(inc["incident_id"])
                hit_kinds.append(inc["kind"])
        ids.append(",".join(hit_overlap))
        kinds.append(",".join(dict.fromkeys(hit_kinds)))
        matched_ids.append(",".join(hit_any))
    out["incident_ids"] = ids
    out["incident_kinds"] = kinds
    out["incident_name_match"] = matched_ids
    out["overlaps_sourced_incident"] = out["incident_ids"].ne("")
    return out


def tape_universe(catalog: pd.DataFrame) -> pd.DataFrame:
    """Yield-bearing stablecoins only. Credit events inside that set are kept."""
    tagged = catalog if "incident_name_match" in catalog.columns else tag_incidents(catalog)
    if "is_yield_bearing_stable" not in tagged.columns:
        tagged = mark_yield_bearing(tagged)
    mask = tagged["is_yield_bearing_stable"].fillna(False).astype(bool)
    return tagged.loc[mask].drop_duplicates(["chain_id", "address"]).reset_index(drop=True)


def hist_path(chain_id: int, address: str) -> Path:
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    return HIST_DIR / f"{int(chain_id)}_{address.lower()}.csv"


def fetch_slim_history(chain_id: int, address: str, *, sess=None) -> pd.DataFrame:
    """Daily tape. ``includeApyBreakdown`` is what returns ptPrice, syPrice, totalPt, totalSy.

    Without that flag the payload is only APY and TVL. Breakdown objects are dropped
    before the file is cached.
    """
    sess = sess or _session()
    last_exc: Exception | None = None
    payload: dict | None = None
    for attempt in range(3):
        try:
            resp = sess.get(
                f"{PENDLE_BASE}/v3/{int(chain_id)}/markets/{address}/historical-data",
                params={"time_frame": "day", "includeApyBreakdown": "true"},
                timeout=90,
            )
            resp.raise_for_status()
            payload = resp.json()
            last_exc = None
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    rows = (payload or {}).get("results") or []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keep = [c for c in SLIM_COLS if c in df.columns]
    out = df[keep].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
    out["chain_id"] = int(chain_id)
    out["address"] = address.lower()
    return out.reset_index(drop=True)


def load_history(chain_id: int, address: str, *, refresh: bool = False, sess=None) -> pd.DataFrame:
    path = hist_path(chain_id, address)
    if path.exists() and not refresh:
        df = pd.read_csv(path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        # Tapes saved before ptPrice was requested are incomplete.
        if "ptPrice" in df.columns and pd.to_numeric(df["ptPrice"], errors="coerce").notna().any():
            return df
    df = fetch_slim_history(chain_id, address, sess=sess)
    if not df.empty:
        df.to_csv(path, index=False)
    return df


def pull_tapes(
    targets: pd.DataFrame,
    *,
    refresh: bool = False,
    sess=None,
    pause_s: float = 0.2,
    limit: int | None = None,
) -> pd.DataFrame:
    """Fetch or reuse slim daily tapes. Failures stay as manifest rows."""
    rows = []
    frame = targets if limit is None else targets.head(int(limit))
    n = len(frame)
    for i, (_, m) in enumerate(frame.iterrows(), start=1):
        chain_id = int(m["chain_id"])
        address = str(m["address"]).lower()
        path = hist_path(chain_id, address)
        cached = False
        if path.exists() and not refresh:
            header = path.read_text(encoding="utf-8", errors="ignore").split("\n", 1)[0]
            cached = "ptPrice" in header.split(",")
        try:
            df = load_history(chain_id, address, refresh=refresh, sess=sess)
            rows.append(
                {
                    "chain_id": chain_id,
                    "address": address,
                    "name": m.get("name"),
                    "ok": not df.empty,
                    "n_days": int(len(df)),
                    "cached": cached,
                    "error": None if not df.empty else "empty history",
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "chain_id": chain_id,
                    "address": address,
                    "name": m.get("name"),
                    "ok": False,
                    "n_days": 0,
                    "cached": False,
                    "error": str(exc)[:240],
                }
            )
        if not cached:
            time.sleep(pause_s)
        if i == 1 or i % 25 == 0 or i == n:
            ok_n = sum(1 for r in rows if r["ok"])
            print(f"tapes {i}/{n}  ok={ok_n}  last={m.get('name')} {address[:10]}")
    manifest = pd.DataFrame(rows)
    cache_write_csv("pt_tape_manifest", manifest)
    return manifest


def _with_dte(hist: pd.DataFrame, expiry: pd.Timestamp) -> pd.DataFrame:
    d = hist.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d.sort_values("timestamp").reset_index(drop=True)
    if pd.notna(expiry):
        d["days_to_expiry"] = (expiry - d["timestamp"]).dt.total_seconds() / 86400.0
    else:
        d["days_to_expiry"] = pd.NA
    for col in ("ptPrice", "syPrice", "impliedApy", "underlyingApy", "tvl", "totalSy"):
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    if "underlyingApy" in d.columns:
        # PT is quoted in the accounting asset; syPrice also carries the SY's accrual
        # against that asset, so strip it out or the yield is counted twice.
        u = d["underlyingApy"].clip(lower=-0.5).fillna(0.0)
        step_days = d["timestamp"].diff().dt.total_seconds().fillna(0.0) / 86400.0
        log_growth = (np.log1p(u.shift(1).fillna(0.0)) * step_days / 365.0).cumsum()
        d["er_index"] = np.exp(log_growth)
    else:
        d["er_index"] = 1.0
    if "ptPrice" in d.columns and "syPrice" in d.columns:
        d["dollar_mark"] = d["ptPrice"] * d["syPrice"] / d["er_index"]
    if "totalSy" in d.columns and "syPrice" in d.columns:
        d["bid_usd"] = d["totalSy"] * d["syPrice"]
    return d


def _peak_dd(series: pd.Series) -> float | None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty or (s <= 0).all():
        return None
    peak = s.cummax()
    dd = s / peak - 1.0
    return float(dd.min())


def _pick_entry(d: pd.DataFrame) -> pd.Series | None:
    x = d.dropna(subset=["ptPrice", "days_to_expiry"])
    x = x[x["days_to_expiry"] >= 14]
    if x.empty:
        return None
    band = x[(x["days_to_expiry"] >= 60) & (x["days_to_expiry"] <= 120)]
    pool = band if not band.empty else x
    return pool.loc[(pool["days_to_expiry"] - 90).abs().idxmin()]


def _pick_exit(d: pd.DataFrame) -> pd.Series | None:
    x = d.dropna(subset=["ptPrice", "days_to_expiry"])
    if x.empty:
        return None
    tail = x[x["days_to_expiry"] >= 7]
    pool = tail if not tail.empty else x
    return pool.loc[pool["days_to_expiry"].idxmin()]


def performance_row(meta: pd.Series, hist: pd.DataFrame) -> dict[str, Any]:
    """Measurement path, not a trading rule.

    Entry = day closest to 90 DTE inside 60–120d, else closest to 90d with DTE≥14.
    Exit = closest observation with DTE≥7 (latest mark if the market is still far out).
    """
    expiry = meta["expiry"]
    base = {
        "chain_id": int(meta["chain_id"]),
        "chain": meta.get("chain"),
        "name": meta.get("name"),
        "protocol": meta.get("protocol"),
        "address": str(meta["address"]).lower(),
        "expiry": expiry,
        "expired": bool(meta.get("expired")),
        "is_stable": bool(meta.get("is_stable")),
        "n_prior_expiries": int(meta.get("n_prior_expiries") or 0),
        "n_prior_matured_before_list": int(meta.get("n_prior_matured_before_list") or 0),
        "incident_ids": meta.get("incident_ids") or "",
        "incident_kinds": meta.get("incident_kinds") or "",
        "overlaps_sourced_incident": bool(meta.get("overlaps_sourced_incident")),
    }
    if hist is None or hist.empty or "ptPrice" not in hist.columns:
        return {**base, "ok": False, "error": "no ptPrice history", "n_days": 0}
    d = _with_dte(hist, expiry)
    entry = _pick_entry(d)
    exit_row = _pick_exit(d)
    if entry is None or exit_row is None:
        return {**base, "ok": False, "error": "no entry/exit row", "n_days": int(len(d))}
    path = d[(d["timestamp"] >= entry["timestamp"]) & (d["timestamp"] <= exit_row["timestamp"])]
    pt_entry = float(entry["ptPrice"])
    pt_exit = float(exit_row["ptPrice"])
    sy_entry = float(entry["syPrice"]) if pd.notna(entry.get("syPrice")) else None
    sy_exit = float(exit_row["syPrice"]) if pd.notna(exit_row.get("syPrice")) else None
    dollar_entry = float(entry["dollar_mark"]) if pd.notna(entry.get("dollar_mark")) else None
    dollar_exit = float(exit_row["dollar_mark"]) if pd.notna(exit_row.get("dollar_mark")) else None
    accounting_return = (pt_exit / pt_entry - 1.0) if pt_entry else None
    dollar_return = (dollar_exit / dollar_entry - 1.0) if dollar_entry and dollar_exit else None
    bid = d["bid_usd"] if "bid_usd" in d.columns else pd.Series(dtype=float)
    tvl = d["tvl"] if "tvl" in d.columns else pd.Series(dtype=float)
    implied = d["impliedApy"] if "impliedApy" in d.columns else pd.Series(dtype=float)
    dte = d["days_to_expiry"]
    stress = implied.notna() & dte.notna() & (dte >= 14) & (implied >= IMPLIED_STRESS)
    exit_dte = float(exit_row["days_to_expiry"])
    near_expiry = bool(meta.get("expired")) and exit_dte <= 21
    return {
        **base,
        "ok": True,
        "error": None,
        "n_days": int(len(d)),
        "first_day": str(d["timestamp"].min())[:10],
        "last_day": str(d["timestamp"].max())[:10],
        "entry_date": str(entry["timestamp"])[:10],
        "entry_dte": float(entry["days_to_expiry"]),
        "exit_date": str(exit_row["timestamp"])[:10],
        "exit_dte": exit_dte,
        "exit_kind": "near_expiry" if near_expiry else "latest_mark",
        "pt_entry": pt_entry,
        "pt_exit": pt_exit,
        "sy_entry": sy_entry,
        "sy_exit": sy_exit,
        "sy_min": float(d["syPrice"].min()) if "syPrice" in d.columns and d["syPrice"].notna().any() else None,
        "sy_median": float(d["syPrice"].median()) if "syPrice" in d.columns and d["syPrice"].notna().any() else None,
        "accounting_return": accounting_return,
        "dollar_return": dollar_return,
        "asset_drift": (
            (1.0 + dollar_return) / (1.0 + accounting_return) - 1.0
            if dollar_return is not None and accounting_return is not None
            else None
        ),
        "max_dd_dollar": _peak_dd(path["dollar_mark"]) if "dollar_mark" in path.columns else None,
        "max_dd_sy": _peak_dd(d["syPrice"]) if "syPrice" in d.columns else None,
        "implied_entry": float(entry["impliedApy"]) if pd.notna(entry.get("impliedApy")) else None,
        "n_days_implied_ge_100pct": int(stress.sum()),
        "tvl_median": float(tvl.median()) if tvl.notna().any() else None,
        "tvl_max": float(tvl.max()) if tvl.notna().any() else None,
        "bid_usd_median": float(bid.median()) if bid.notna().any() else None,
        "bid_usd_p10": float(bid.quantile(0.10)) if bid.notna().any() else None,
        "bid_usd_min": float(bid.min()) if bid.notna().any() else None,
    }


def performance_table(targets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, meta in targets.iterrows():
        path = hist_path(int(meta["chain_id"]), str(meta["address"]))
        hist = pd.DataFrame()
        if path.exists():
            hist = pd.read_csv(path)
        rows.append(performance_row(meta, hist))
    out = pd.DataFrame(rows)
    if not out.empty:
        cache_write_csv("pt_basket_performance", out)
    return out


def add_distress_flags(perf: pd.DataFrame) -> pd.DataFrame:
    """Flag distress. Rows stay in the table either way."""
    out = perf.copy()
    if out.empty:
        return out
    stable = out["is_stable"].fillna(False).astype(bool)
    sy_dd = pd.to_numeric(out.get("max_dd_sy"), errors="coerce")
    sy_min = pd.to_numeric(out.get("sy_min"), errors="coerce")
    sy_med = pd.to_numeric(out.get("sy_median"), errors="coerce")
    # Dollar-like SY (stables, USD0++) rather than ETH/BTC oracles, which move for beta.
    dollar_sy = stable | (sy_med.notna() & sy_med.between(0.5, 2.0))
    pt_exit = pd.to_numeric(out.get("pt_exit"), errors="coerce")
    exit_dte = pd.to_numeric(out.get("exit_dte"), errors="coerce")
    implied_days = pd.to_numeric(out.get("n_days_implied_ge_100pct"), errors="coerce").fillna(0)
    tvl_max = pd.to_numeric(out.get("tvl_max"), errors="coerce").fillna(0)
    kinds = out.get("incident_kinds", pd.Series("", index=out.index)).fillna("")
    serious = kinds.str.contains("solvency|terms_change|secondary_depeg", regex=True)
    out["flag_sy_drawdown"] = dollar_sy & sy_dd.notna() & (sy_dd <= SY_DRAWDOWN_FLAG)
    out["flag_sy_level"] = dollar_sy & sy_min.notna() & (sy_min < SY_LEVEL_FLAG)
    out["flag_implied_stress"] = implied_days > 0
    out["flag_pt_not_to_par"] = (
        dollar_sy
        & out["expired"].fillna(False).astype(bool)
        & pt_exit.notna()
        & (pt_exit < PT_PAR_FLAG)
        & exit_dte.notna()
        & (exit_dte <= 21)
    )
    data_flag = (
        out["flag_sy_drawdown"]
        | out["flag_sy_level"]
        | out["flag_implied_stress"]
        | out["flag_pt_not_to_par"]
    )
    # Venue wicks (USDe on Binance) need a tape flag too — the daily bar often did not move.
    out["on_credit_watchlist"] = (
        (out["overlaps_sourced_incident"].fillna(False).astype(bool) & serious)
        | (data_flag & (tvl_max >= WATCHLIST_MIN_TVL_MAX))
    )
    if not out.empty:
        cache_write_csv("pt_basket_performance", out)
        watch = out.loc[out["on_credit_watchlist"]].copy()
        cache_write_csv("pt_credit_watchlist", watch)
    return out


def _passes_screen(d: pd.DataFrame) -> pd.Series:
    """01a filters on one daily tape. Liquidity is that day's TVL."""
    gap = d["impliedApy"] - d["underlyingApy"]
    return (
        d["days_to_expiry"].ge(SCREEN_MIN_DTE)
        & d["tvl"].ge(SCREEN_MIN_TVL_USD)
        & gap.ge(SCREEN_MIN_GAP)
        & d["underlyingApy"].gt(0)
        & d["underlyingApy"].lt(SCREEN_MAX_UNDERLYING)
        & d["impliedApy"].notna()
    )


def _incident_during_hold(meta: pd.Series, entry: pd.Timestamp, exit_ts: pd.Timestamp) -> str:
    ids: list[str] = []
    for inc in CREDIT_INCIDENTS:
        if not _incident_name_hit(meta, inc):
            continue
        start = _parse_ts(inc["start"])
        end = _parse_ts(inc["end"])
        if pd.isna(start) or pd.isna(end) or pd.isna(entry) or pd.isna(exit_ts):
            continue
        if entry <= end + pd.Timedelta(days=1) and exit_ts >= start:
            ids.append(inc["incident_id"])
    return ",".join(ids)


def _forward_from_entry(d: pd.DataFrame, entry_ts: pd.Timestamp) -> dict[str, Any]:
    """Buy on the signal day, hold to the last print with at least 7 days left."""
    path = d.loc[d["timestamp"] >= entry_ts].copy()
    if path.empty:
        return {"ok": False}
    entry = path.iloc[0]
    if "ptPrice" not in path.columns or pd.isna(entry.get("ptPrice")):
        return {"ok": False}
    priced = path.dropna(subset=["ptPrice"])
    tail = priced.loc[priced["days_to_expiry"] >= 7]
    pool = tail if not tail.empty else priced
    exit_row = pool.loc[pool["days_to_expiry"].idxmin()]
    held = path.loc[(path["timestamp"] >= entry["timestamp"]) & (path["timestamp"] <= exit_row["timestamp"])]
    pt_entry = float(entry["ptPrice"]) if pd.notna(entry.get("ptPrice")) else None
    pt_exit = float(exit_row["ptPrice"])
    dollar_entry = float(entry["dollar_mark"]) if pd.notna(entry.get("dollar_mark")) else None
    dollar_exit = float(exit_row["dollar_mark"]) if pd.notna(exit_row.get("dollar_mark")) else None
    accounting_return = (pt_exit / pt_entry - 1.0) if pt_entry else None
    dollar_return = (dollar_exit / dollar_entry - 1.0) if dollar_entry and dollar_exit else None
    hold_days = float((exit_row["timestamp"] - entry["timestamp"]).total_seconds() / 86400.0)
    return {
        "ok": True,
        "exit_date": str(exit_row["timestamp"])[:10],
        "exit_dte": float(exit_row["days_to_expiry"]),
        "hold_days": hold_days,
        "accounting_return": accounting_return,
        "dollar_return": dollar_return,
        "asset_drift": (
            (1.0 + dollar_return) / (1.0 + accounting_return) - 1.0
            if dollar_return is not None and accounting_return is not None
            else None
        ),
        "accounting_return_ann": (
            (1.0 + accounting_return) ** (365.0 / hold_days) - 1.0
            if accounting_return is not None and accounting_return > -1.0 and hold_days >= 7
            else None
        ),
        "dollar_return_ann": (
            (1.0 + dollar_return) ** (365.0 / hold_days) - 1.0
            if dollar_return is not None and dollar_return > -1.0 and hold_days >= 7
            else None
        ),
        "max_dd_dollar": _peak_dd(held["dollar_mark"]) if "dollar_mark" in held.columns else None,
        "max_dd_sy_forward": _peak_dd(held["syPrice"]) if "syPrice" in held.columns else None,
    }


def screen_spells(targets: pd.DataFrame) -> pd.DataFrame:
    """Each time a yield-bearing stable newly passes the 01a screen.

    A spell starts on the first passing day and continues while the market
    keeps passing. Performance is a buy on that first day, held to near expiry,
    including names that later break. This is not a sized portfolio.
    """
    rows: list[dict[str, Any]] = []
    n_with_tape = 0
    for _, meta in targets.iterrows():
        path = hist_path(int(meta["chain_id"]), str(meta["address"]))
        if not path.exists():
            continue
        hist = pd.read_csv(path)
        if hist.empty or "impliedApy" not in hist.columns:
            continue
        n_with_tape += 1
        expiry = meta["expiry"] if isinstance(meta["expiry"], pd.Timestamp) else _parse_ts(meta["expiry"])
        d = _with_dte(hist, expiry)
        for col in ("impliedApy", "underlyingApy", "tvl"):
            if col not in d.columns:
                d[col] = pd.NA
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=["timestamp"]).sort_values("timestamp")
        if "days_to_expiry" not in d.columns:
            continue
        d["passes"] = _passes_screen(d).fillna(False)
        d["new_spell"] = d["passes"] & ~d["passes"].shift(1, fill_value=False)
        d["spell_id"] = d["new_spell"].cumsum()
        passing = d.loc[d["passes"]]
        if passing.empty:
            continue
        for spell_id, g in passing.groupby("spell_id", sort=True):
            entry = g.iloc[0]
            last = g.iloc[-1]
            entry_ts = entry["timestamp"]
            forward = _forward_from_entry(d, entry_ts)
            later = d.loc[d["timestamp"] > last["timestamp"]]
            later_alive = later.loc[later["days_to_expiry"] >= SCREEN_MIN_DTE] if "days_to_expiry" in later.columns else later
            left_screen = bool(len(later_alive) and (~later_alive["passes"]).any()) if len(later_alive) else False
            exit_ts = _parse_ts(forward.get("exit_date")) if forward.get("ok") else last["timestamp"]
            rows.append(
                {
                    "chain_id": int(meta["chain_id"]),
                    "chain": meta.get("chain"),
                    "name": meta.get("name"),
                    "protocol": meta.get("protocol"),
                    "address": str(meta["address"]).lower(),
                    "expiry": meta.get("expiry"),
                    "expired": bool(meta.get("expired")),
                    "spell_id": int(spell_id),
                    "entry_date": str(entry_ts)[:10],
                    "entry_dte": float(entry["days_to_expiry"]),
                    "entry_implied": float(entry["impliedApy"]),
                    "entry_underlying": float(entry["underlyingApy"]),
                    "entry_gap": float(entry["impliedApy"] - entry["underlyingApy"]),
                    "entry_tvl": float(entry["tvl"]),
                    "n_pass_days": int(len(g)),
                    "screen_end_date": str(last["timestamp"])[:10],
                    "screen_end_dte": float(last["days_to_expiry"]),
                    "left_screen_before_30d": left_screen,
                    "incident_during_hold": _incident_during_hold(meta, entry_ts, exit_ts if pd.notna(exit_ts) else last["timestamp"]),
                    **forward,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out.attrs["n_with_tape"] = n_with_tape
        cache_write_csv("pt_screen_spells", out)
    return out


ASSET_DRIFT_FLAG = -0.01
GAP_BANDS = (0.01, 0.02, 0.04, 0.08, 10.0)
GAP_BAND_LABELS = ("1–2pp", "2–4pp", "4–8pp", "8pp+")


def first_pass_trades(spells: pd.DataFrame) -> pd.DataFrame:
    """One trade per market: buy on the first screen pass, hold to the last print ≥7 DTE."""
    if spells is None or spells.empty:
        return pd.DataFrame()
    priced = spells.loc[spells["ok"].astype(bool)].copy()
    priced["entry_date"] = pd.to_datetime(priced["entry_date"], utc=True)
    priced["exit_date"] = pd.to_datetime(priced["exit_date"], utc=True)
    first = (
        priced.sort_values("entry_date")
        .groupby(["chain_id", "address"], as_index=False)
        .head(1)
        .copy()
    )
    first["expired"] = first["expired"].astype(bool)
    first["gap_band"] = pd.cut(
        first["entry_gap"], list(GAP_BANDS), right=False, labels=list(GAP_BAND_LABELS)
    )
    first["asset_loss_flag"] = pd.to_numeric(first["asset_drift"], errors="coerce") <= ASSET_DRIFT_FLAG
    first["rate_capture_pp"] = first["accounting_return_ann"] - first["entry_implied"]
    return first.reset_index(drop=True)


def _dist(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {}
    return {
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p5": float(s.quantile(0.05)),
        "p25": float(s.quantile(0.25)),
        "p75": float(s.quantile(0.75)),
        "p95": float(s.quantile(0.95)),
        "min": float(s.min()),
        "max": float(s.max()),
    }


def strategy_return_summary(trades: pd.DataFrame) -> pd.DataFrame:
    """Distribution of finished first-pass trades, locked-rate vs USD terms."""
    fin = trades.loc[trades["expired"]]
    rows = []
    for label, col in (
        ("Entry implied APR (locked rate)", "entry_implied"),
        ("PT return, asset terms (annualised)", "accounting_return_ann"),
        ("PT return, USD terms (annualised)", "dollar_return_ann"),
        ("PT return, USD terms (holding period)", "dollar_return"),
        ("Asset drift over the hold", "asset_drift"),
        ("Worst USD drawdown during the hold", "max_dd_dollar"),
    ):
        rows.append({"measure": label, **_dist(fin[col])})
    out = pd.DataFrame(rows)
    out.attrs["n"] = int(len(fin))
    out.attrs["n_loss"] = int((fin["dollar_return"] < 0).sum())
    out.attrs["n_asset_flag"] = int(fin["asset_loss_flag"].sum())
    out.attrs["median_hold_days"] = float(fin["hold_days"].median())
    out.attrs["median_entry_dte"] = float(fin["entry_dte"].median())
    out.attrs["median_rate_capture_pp"] = float(fin["rate_capture_pp"].median())
    return out


def gap_band_table(trades: pd.DataFrame) -> pd.DataFrame:
    fin = trades.loc[trades["expired"]]
    return (
        fin.groupby("gap_band", observed=True)
        .agg(
            n=("dollar_return", "size"),
            median_entry_implied=("entry_implied", "median"),
            median_usd_ann=("dollar_return_ann", "median"),
            p5_usd_ann=("dollar_return_ann", lambda s: s.quantile(0.05)),
            n_loss=("dollar_return", lambda s: int((s < 0).sum())),
            n_asset_flag=("asset_loss_flag", "sum"),
        )
        .reset_index()
    )


def typical_trade(trades: pd.DataFrame) -> pd.Series:
    """Finished trade whose annualised USD return sits closest to the median."""
    fin = trades.loc[trades["expired"]].dropna(subset=["dollar_return_ann"])
    med = fin["dollar_return_ann"].median()
    return fin.loc[(fin["dollar_return_ann"] - med).abs().idxmin()]


def poor_scenarios(trades: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """Worst finished trades by USD holding-period return, with the driver."""
    fin = trades.loc[trades["expired"]].sort_values("dollar_return").head(n).copy()

    def _driver(r: pd.Series) -> str:
        if r["asset_drift"] is not None and r["asset_drift"] <= ASSET_DRIFT_FLAG:
            return "asset value fell (SY USD price under its accrual)"
        if r["entry_implied"] < 0.06:
            return "low locked rate"
        return "short hold / low rate"

    fin["driver"] = fin.apply(_driver, axis=1)
    return fin


def plot_strategy_returns(trades: pd.DataFrame, *, save_path: Path | None = None):
    import matplotlib.pyplot as plt

    fin = trades.loc[trades["expired"]].dropna(subset=["dollar_return_ann"]).copy()
    flag = fin["asset_loss_flag"].fillna(False)
    ann = fin["dollar_return_ann"] * 100
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    clipped = ann.clip(-35, 60)
    bins = list(range(-35, 62, 2))
    ax.hist(clipped[~flag], bins=bins, color="#2f5d8c", alpha=0.85, label="asset held value")
    ax.hist(clipped[flag], bins=bins, color="#c45c26", alpha=0.9, label="asset value fell ≥1%")
    for q, ls, lab in ((0.5, "-", "median"), (0.05, ":", "5th pct")):
        v = ann.quantile(q)
        ax.axvline(v, color="k", ls=ls, lw=1, label=f"{lab} {v:.1f}%")
    ax.axvline(0, color="#8c4a3a", lw=0.8)
    ax.set_title("Annualised USD return per trade (first pass, held to ≥7 DTE)")
    ax.set_xlabel("% p.a. (clipped to −35…60)")
    ax.set_ylabel("trades")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    x = fin["entry_implied"] * 100
    ax.scatter(x[~flag], ann[~flag], s=14, color="#2f5d8c", alpha=0.7)
    ax.scatter(x[flag], ann[flag], s=26, color="#c45c26", alpha=0.95)
    ax.plot([0, 50], [0, 50], color="grey", lw=0.8, ls="--", label="return = locked rate")
    for _, r in fin.loc[fin["dollar_return"] < 0].iterrows():
        ax.annotate(
            str(r["name"]),
            (r["entry_implied"] * 100, r["dollar_return_ann"] * 100),
            xytext=(4, -3),
            textcoords="offset points",
            fontsize=7,
        )
    ax.set_xlim(0, 50)
    ax.set_ylim(-35, 60)
    n_out = int(((x > 50) | (ann > 60)).sum())
    if n_out:
        ax.text(0.98, 0.02, f"{n_out} trade(s) above axis limits", transform=ax.transAxes,
                ha="right", fontsize=7, color="grey")
    ax.set_xlabel("entry implied APR (locked rate), %")
    ax.set_ylabel("realised USD return, % p.a.")
    ax.set_title("Realised return vs rate locked at entry")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.scatter(fin.loc[~flag, "entry_date"], ann[~flag], s=14, color="#2f5d8c", alpha=0.7)
    ax.scatter(fin.loc[flag, "entry_date"], ann[flag], s=26, color="#c45c26", alpha=0.95)
    q = fin.set_index("entry_date")["dollar_return_ann"].resample("QE").median() * 100
    ax.plot(q.index, q.values, color="k", lw=1.5, marker="o", ms=3, label="quarterly median")
    ax.axhline(0, color="#8c4a3a", lw=0.8)
    ax.set_ylim(-35, 60)
    ax.set_title("Return by entry date")
    ax.set_ylabel("% p.a.")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    bands = gap_band_table(trades)
    ax.bar(bands["gap_band"].astype(str), bands["median_usd_ann"] * 100, color="#6b8f71", label="median")
    ax.scatter(bands["gap_band"].astype(str), bands["p5_usd_ann"] * 100, color="#c45c26", zorder=3, label="5th pct")
    for i, r in bands.iterrows():
        ax.text(i, r["median_usd_ann"] * 100 + 0.5, f"n={int(r['n'])}", ha="center", fontsize=8)
    ax.axhline(0, color="#8c4a3a", lw=0.8)
    ax.set_title("Return by entry gap (implied − underlying)")
    ax.set_ylabel("USD return, % p.a.")
    ax.legend(fontsize=8)

    fig.suptitle(
        f"Historical 01a screen at {SCREEN_MIN_GAP * 100:.0f}pp gap — {len(fin)} finished trades",
        y=1.0,
        fontsize=13,
    )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig
