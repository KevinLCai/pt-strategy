"""Backtest helpers for notebooks 06a and 03b.

Q1 (06a) — Do incentive / points programmes coincide with richer PT fixed yields?
Q2 (03b) — How did prior Arbitrum PT-sUSDai markets behave (HTM / entry timing)?

All remote pulls cache under data/backtest/. Failures surface as errors — no silent fills.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PENDLE_BASE = "https://api-v2.pendle.finance/core"
USER_AGENT = "pt-strategy/0.1 (+backtest)"
REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "backtest"

# Known Arbitrum sUSDai Pendle markets (from /v2/markets/all name filter; refresh in notebook).
# Our live trade is Feb 2027.
ARB_SUSDAI_MARKETS = [
    {
        "address": "0x43023675c804a759cbf900da83dbcc97ee2afbe7",
        "expiry": "2025-11-20",
        "name": "sUSDai",
        "status": "expired",
    },
    {
        "address": "0x2092fa5d02276b3136a50f3c2c3a6ed45413183e",
        "expiry": "2026-02-19",
        "name": "sUSDai",
        "status": "expired",
    },
    {
        "address": "0x299674f6da858f903d77486fba50bc9f2e0db24d",
        "expiry": "2026-06-18",
        "name": "sUSDai",
        "status": "expired",
    },
    {
        "address": "0xcbf629c8d396b1261f81f55175afa010e94787d8",
        "expiry": "2026-10-15",
        "name": "sUSDai",
        "status": "expired",
    },
    {
        "address": "0xf86119a39f8654f38acbbd5488bd83f3f51983c8",
        "expiry": "2027-02-25",
        "name": "sUSDai",
        "status": "active",
    },
    {
        "address": "0x37fcd69d332a92a967194016b57ef4ff42bb4607",
        "expiry": "2027-06-24",
        "name": "sUSDai",
        "status": "active",
    },
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ensure_cache() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def cache_write(name: str, payload: Any, *, meta: dict | None = None) -> Path:
    _ensure_cache()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = CACHE_DIR / f"{name}_{ts}.json"
    envelope = {"name": name, "fetched_at_utc": utc_now_iso(), "meta": meta or {}, "data": payload}
    path.write_text(json.dumps(envelope, indent=2, default=str))
    (CACHE_DIR / f"{name}_latest.json").write_text(path.read_text())
    return path


def cache_write_csv(name: str, df: pd.DataFrame) -> Path:
    _ensure_cache()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = CACHE_DIR / f"{name}_{ts}.csv"
    df.to_csv(path, index=False)
    df.to_csv(CACHE_DIR / f"{name}_latest.csv", index=False)
    return path


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return s


def fetch_markets_all(*, is_active: bool | None = None, sess: requests.Session | None = None) -> list[dict]:
    sess = sess or _session()
    out: list[dict] = []
    skip = 0
    params: dict[str, Any] = {"limit": 100, "skip": 0}
    if is_active is not None:
        params["isActive"] = "true" if is_active else "false"
    while True:
        params["skip"] = skip
        resp = sess.get(f"{PENDLE_BASE}/v2/markets/all", params=params, timeout=90)
        resp.raise_for_status()
        payload = resp.json()
        page = payload.get("results") or []
        out.extend(page)
        total = int(payload.get("total") or 0)
        if not page or len(out) >= total:
            break
        skip += 100
        time.sleep(0.15)
    return out


def market_has_points(m: dict) -> bool:
    pts = m.get("points") or []
    return bool(pts)


def market_row(m: dict) -> dict[str, Any]:
    details = m.get("details") or {}
    addr = str(m.get("address") or "")
    if "-" in addr and addr.split("-")[0].isdigit():
        # sometimes "42161-0x..."
        addr = addr.split("-", 1)[-1]
    return {
        "chain_id": m.get("chainId"),
        "name": m.get("name"),
        "address": addr.lower(),
        "expiry": m.get("expiry"),
        "protocol": m.get("protocol"),
        "implied_apy": details.get("impliedApy"),
        "underlying_apy": details.get("underlyingApy"),
        "liquidity_usd": details.get("liquidity"),
        "has_points": market_has_points(m),
        "points": m.get("points") or [],
        "is_active": m.get("isActive", True),
    }


def build_cross_section(
    markets: list[dict],
    *,
    min_liquidity_usd: float = 500_000.0,
    min_days_to_expiry: float = 30.0,
    now: datetime | None = None,
) -> pd.DataFrame:
    """One row per market for incentive-premium test (spot cross-section)."""
    now = now or datetime.now(timezone.utc)
    rows = []
    for m in markets:
        r = market_row(m)
        if r["implied_apy"] is None or r["underlying_apy"] is None:
            continue
        if r["liquidity_usd"] is None or float(r["liquidity_usd"]) < min_liquidity_usd:
            continue
        exp = r.get("expiry")
        if not exp:
            continue
        try:
            expiry = datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
        except Exception:
            continue
        days = (expiry - now).total_seconds() / 86400.0
        if days < min_days_to_expiry:
            continue
        gap = float(r["implied_apy"]) - float(r["underlying_apy"])
        rows.append({**r, "days_to_expiry": days, "gap": gap})
    df = pd.DataFrame(rows)
    if not df.empty:
        cache_write_csv("cross_section_spot", df)
    return df


def welch_ttest(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Two-sided Welch t-test without scipy dependency."""
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        return {"ok": False, "error": f"need n>=3 each side; got {n1}, {n2}"}
    m1, m2 = float(a.mean()), float(b.mean())
    v1, v2 = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return {"ok": False, "error": "zero pooled SE"}
    t = (m1 - m2) / se
    # Welch–Satterthwaite df
    num = (v1 / n1 + v2 / n2) ** 2
    den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    df = num / den if den else float("nan")
    # two-sided p via regularized beta / incomplete beta approximation for t
    p = _t_sf_two_sided(abs(t), df)
    return {
        "ok": True,
        "n_points": n1,
        "n_no_points": n2,
        "mean_points": m1,
        "mean_no_points": m2,
        "diff": m1 - m2,
        "t_stat": t,
        "df": df,
        "p_value_two_sided": p,
        "significant_5pct": bool(p is not None and p < 0.05),
    }


def _t_sf_two_sided(t_abs: float, df: float) -> float | None:
    """Two-sided survival function for Student's t using incomplete beta relation."""
    if df is None or df != df or df <= 0 or t_abs != t_abs:
        return None
    try:
        # P(|T|>t) = IncompleteBeta_reg(df/2, 1/2, df/(df+t^2))
        x = df / (df + t_abs * t_abs)
        # regularized incomplete beta I_x(a,b)
        return float(_betainc_reg(df / 2.0, 0.5, x))
    except Exception:
        return None


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a,b) via continued fraction (Lentz)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    # Use symmetry if needed for convergence
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _betainc_reg(b, a, 1.0 - x)
    # continued fraction
    def betacf(aa, bb, xx):
        max_iter = 200
        eps = 3e-10
        am, bm = 1.0, 1.0
        az = 1.0
        qab = aa + bb
        qap = aa + 1.0
        qam = aa - 1.0
        bz = 1.0 - qab * xx / qap
        for m in range(1, max_iter + 1):
            em = float(m)
            tem = em + em
            d = em * (bb - em) * xx / ((qam + tem) * (aa + tem))
            ap = az + d * am
            bp = bz + d * bm
            d = -(aa + em) * (qab + em) * xx / ((aa + tem) * (qap + tem))
            app = ap + d * az
            bpp = bp + d * bz
            am, bm = ap / bpp, bp / bpp
            az, bz = app / bpp, 1.0
            if abs(az - am) < eps * abs(az):
                return az
        return az

    from math import lgamma, exp

    ln_beta = lgamma(a) + lgamma(b) - lgamma(a + b)
    front = exp(math.log(max(x, 1e-300)) * a + math.log(max(1 - x, 1e-300)) * b - ln_beta) / a
    return front * betacf(a, b, x)


def mann_whitney_u(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Two-sided Mann–Whitney U with normal approximation (tie-corrected roughly)."""
    a = pd.to_numeric(a, errors="coerce").dropna().tolist()
    b = pd.to_numeric(b, errors="coerce").dropna().tolist()
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        return {"ok": False, "error": f"need n>=3; got {n1},{n2}"}
    combined = [(x, 0) for x in a] + [(y, 1) for y in b]
    combined.sort(key=lambda z: z[0])
    # average ranks for ties
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg
        i = j
    r1 = sum(ranks[k] for k, (_, g) in enumerate(combined) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)
    mu = n1 * n2 / 2.0
    sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    if sigma == 0:
        return {"ok": False, "error": "zero sigma"}
    z = (u - mu) / sigma
    # two-sided from normal
    p = 2.0 * (1.0 - _phi(abs(z)))
    return {
        "ok": True,
        "n_points": n1,
        "n_no_points": n2,
        "U": u,
        "z": z,
        "p_value_two_sided": p,
        "significant_5pct": p < 0.05,
    }


def _phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def one_sample_ttest(x: pd.Series | list[float], mu: float = 0.0) -> dict[str, Any]:
    """Two-sided one-sample t-test of mean(x) against ``mu`` (no scipy)."""
    s = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    n = len(s)
    if n < 3:
        return {"ok": False, "error": f"need n>=3; got {n}", "n": n}
    mean = float(s.mean())
    sd = float(s.std(ddof=1))
    if sd == 0:
        return {"ok": False, "error": "zero sd", "n": n, "mean": mean}
    se = sd / math.sqrt(n)
    t = (mean - mu) / se
    df = float(n - 1)
    p = _t_sf_two_sided(abs(t), df)
    return {
        "ok": True,
        "n": n,
        "mean": mean,
        "sd": sd,
        "mu": mu,
        "t_stat": t,
        "df": df,
        "p_value_two_sided": p,
        "significant_5pct": bool(p is not None and p < 0.05),
    }


def incentive_premium_tests(cross: pd.DataFrame, metric: str = "gap") -> dict[str, Any]:
    if cross.empty or metric not in cross.columns:
        return {"ok": False, "error": "empty cross-section"}
    pts = cross.loc[cross["has_points"], metric]
    nop = cross.loc[~cross["has_points"], metric]
    out = {
        "metric": metric,
        "summary": {
            "n_points": int(pts.shape[0]),
            "n_no_points": int(nop.shape[0]),
            "mean_points": float(pts.mean()) if len(pts) else None,
            "mean_no_points": float(nop.mean()) if len(nop) else None,
            "median_points": float(pts.median()) if len(pts) else None,
            "median_no_points": float(nop.median()) if len(nop) else None,
        },
        "welch_t": welch_ttest(pts, nop),
        "mann_whitney": mann_whitney_u(pts, nop),
        "caveat": (
            "Cross-section is one snapshot; markets are not i.i.d. "
            "Treat p-values as descriptive, not definitive causal proof."
        ),
    }
    cache_write("incentive_premium_tests", out)
    return out


def points_maturity_transitions(
    markets: list[dict] | None = None,
    *,
    sess: requests.Session | None = None,
) -> pd.DataFrame:
    """Chronological points ON↔OFF flips for the same name+protocol+chain.

    Uses the *current* ``points[]`` flag on each market object (Pendle does not
    publish historical season start/end). Expired-market flags can be stale —
    treat transitions as candidate list, then confirm with histories.
    """
    sess = sess or _session()
    if markets is None:
        markets = fetch_markets_all(is_active=True, sess=sess) + fetch_markets_all(
            is_active=False, sess=sess
        )
    rows = [market_row(m) for m in markets]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["expiry_dt"] = pd.to_datetime(df["expiry"], utc=True, errors="coerce")
    flips: list[dict[str, Any]] = []
    for (name, proto, chain), g in df.groupby(["name", "protocol", "chain_id"], dropna=False):
        g = g.sort_values("expiry_dt")
        if len(g) < 2:
            continue
        pts = g["has_points"].tolist()
        if len(set(pts)) < 2:
            continue
        for i in range(1, len(g)):
            if pts[i] == pts[i - 1]:
                continue
            flips.append(
                {
                    "name": name,
                    "protocol": proto,
                    "chain_id": int(chain) if pd.notna(chain) else None,
                    "from_expiry": str(g.iloc[i - 1]["expiry"]),
                    "to_expiry": str(g.iloc[i]["expiry"]),
                    "from_points": bool(pts[i - 1]),
                    "to_points": bool(pts[i]),
                    "transition": "OFF→ON" if pts[i] and not pts[i - 1] else "ON→OFF",
                    "from_address": g.iloc[i - 1]["address"],
                    "to_address": g.iloc[i]["address"],
                    "from_liquidity_usd": g.iloc[i - 1].get("liquidity_usd"),
                    "to_liquidity_usd": g.iloc[i].get("liquidity_usd"),
                }
            )
    out = pd.DataFrame(flips)
    if not out.empty:
        cache_write_csv("points_maturity_transitions", out)
    return out


def dte_matched_points_flip(
    name: str,
    chain_id: int,
    *,
    markets: list[dict] | None = None,
    min_days_per_bucket: int = 8,
    max_implied: float = 0.45,
    sess: requests.Session | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """DTE-bucketed implied/gap for successive maturities of one name on one chain.

    Returns (per_maturity_bucket stats, uplift by bucket, cleaned histories keyed by expiry).
    """
    sess = sess or _session()
    if markets is None:
        markets = fetch_markets_all(is_active=True, sess=sess) + fetch_markets_all(
            is_active=False, sess=sess
        )
    rows = []
    for m in markets:
        r = market_row(m)
        if r["name"] != name or int(r["chain_id"] or -1) != int(chain_id):
            continue
        rows.append(r)
    meta = pd.DataFrame(rows)
    if meta.empty:
        return pd.DataFrame(), pd.DataFrame(), {}
    meta["expiry_dt"] = pd.to_datetime(meta["expiry"], utc=True, errors="coerce")
    meta = meta.sort_values("expiry_dt")

    buckets = [(14, 60, "14-60"), (60, 120, "60-120"), (120, 200, "120-200"), (200, 400, "200-400")]
    stats: list[dict[str, Any]] = []
    histories: dict[str, pd.DataFrame] = {}
    for _, r in meta.iterrows():
        expiry_key = str(r["expiry"])[:10]
        try:
            hist = fetch_market_history(int(chain_id), str(r["address"]), sess=sess)
        except Exception as exc:  # noqa: BLE001
            stats.append(
                {
                    "name": name,
                    "expiry": expiry_key,
                    "has_points": bool(r["has_points"]),
                    "ok": False,
                    "error": str(exc),
                }
            )
            time.sleep(0.15)
            continue
        time.sleep(0.15)
        if hist.empty or "impliedApy" not in hist.columns:
            continue
        h = hist.copy()
        h["impliedApy"] = pd.to_numeric(h["impliedApy"], errors="coerce")
        h["underlyingApy"] = pd.to_numeric(h.get("underlyingApy"), errors="coerce")
        h["gap"] = h["impliedApy"] - h["underlyingApy"]
        exp = datetime.fromisoformat(expiry_key).replace(tzinfo=timezone.utc)
        h["dte"] = (exp - h["timestamp"]).dt.total_seconds() / 86400.0
        h = h[(h["impliedApy"].between(-0.02, max_implied)) & (h["dte"] >= 14)].copy()
        h["expiry"] = expiry_key
        h["has_points"] = bool(r["has_points"])
        h["name"] = name
        if not h.empty:
            histories[expiry_key] = h
        for lo, hi, lab in buckets:
            sub = h[(h["dte"] >= lo) & (h["dte"] < hi)]
            if len(sub) < min_days_per_bucket:
                continue
            stats.append(
                {
                    "name": name,
                    "chain_id": int(chain_id),
                    "expiry": expiry_key,
                    "has_points": bool(r["has_points"]),
                    "address": r["address"],
                    "bucket": lab,
                    "n_days": int(len(sub)),
                    "mean_implied": float(sub["impliedApy"].mean()),
                    "median_implied": float(sub["impliedApy"].median()),
                    "mean_gap": float(sub["gap"].mean()),
                    "median_gap": float(sub["gap"].median()),
                    "ok": True,
                }
            )

    detail = pd.DataFrame(stats)
    if detail.empty or "bucket" not in detail.columns:
        return detail, pd.DataFrame(), histories

    ok = detail.loc[detail.get("ok", True) == True].copy()  # noqa: E712
    if ok.empty:
        return detail, pd.DataFrame(), histories
    cohort = (
        ok.groupby(["bucket", "has_points"], dropna=False)
        .agg(
            n_markets=("expiry", "nunique"),
            total_days=("n_days", "sum"),
            mean_implied=("mean_implied", "mean"),
            mean_gap=("mean_gap", "mean"),
        )
        .reset_index()
    )
    # uplift within bucket
    uplift_rows = []
    for bucket, g in cohort.groupby("bucket"):
        pts = g.loc[g["has_points"] == True]  # noqa: E712
        nop = g.loc[g["has_points"] == False]  # noqa: E712
        if pts.empty or nop.empty:
            continue
        uplift_rows.append(
            {
                "bucket": bucket,
                "implied_uplift": float(pts["mean_implied"].iloc[0] - nop["mean_implied"].iloc[0]),
                "gap_uplift": float(pts["mean_gap"].iloc[0] - nop["mean_gap"].iloc[0]),
                "n_markets_points": int(pts["n_markets"].iloc[0]),
                "n_markets_no_points": int(nop["n_markets"].iloc[0]),
            }
        )
    uplift = pd.DataFrame(uplift_rows)
    cache_write_csv(f"points_flip_dte_{name}_{chain_id}", detail)
    if not uplift.empty:
        cache_write_csv(f"points_flip_uplift_{name}_{chain_id}", uplift)
    return detail, uplift, histories


def _clean_flip_side_history(
    hist: pd.DataFrame,
    *,
    expiry: str,
    has_points: bool,
    max_implied: float,
) -> pd.DataFrame:
    """Attach DTE and drop near-expiry / absurd implied prints for a flip leg."""
    if hist is None or hist.empty or "impliedApy" not in hist.columns:
        return pd.DataFrame()
    h = hist.copy()
    h["impliedApy"] = pd.to_numeric(h["impliedApy"], errors="coerce")
    h["underlyingApy"] = pd.to_numeric(h.get("underlyingApy"), errors="coerce")
    h["gap"] = h["impliedApy"] - h["underlyingApy"]
    expiry_key = str(expiry)[:10]
    exp = datetime.fromisoformat(expiry_key).replace(tzinfo=timezone.utc)
    h["timestamp"] = pd.to_datetime(h["timestamp"], utc=True)
    h["dte"] = (exp - h["timestamp"]).dt.total_seconds() / 86400.0
    h = h[(h["impliedApy"].between(-0.02, max_implied)) & (h["dte"] >= 14)].copy()
    # Drop absurd gaps (bad underlying prints) so delta_gap is not dominated by a few days
    h = h[h["gap"].notna() & (h["gap"].abs() <= max_implied)]
    h["expiry"] = expiry_key
    h["has_points"] = bool(has_points)
    return h.reset_index(drop=True)


FLIP_METRICS = ("implied", "underlying", "gap")
NONZERO_UNDERLYING_KEY = "all_nonzero_underlying"


def _flip_summary_and_tests(pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-bucket + pooled summary and tests for implied, underlying and gap deltas.

    Adds a pooled robustness group that keeps only pairs with no 0% underlying
    days on either leg.
    """
    groups: list[tuple[str, pd.DataFrame]] = [(str(b), g) for b, g in pairs.groupby("bucket")]
    groups.append(("all", pairs))
    if {"zero_underlying_days_on", "zero_underlying_days_off"} <= set(pairs.columns):
        clean = pairs.loc[
            (pairs["zero_underlying_days_on"] == 0) & (pairs["zero_underlying_days_off"] == 0)
        ]
        if not clean.empty:
            groups.append((NONZERO_UNDERLYING_KEY, clean))

    summary_rows = []
    tests: dict[str, Any] = {}
    for key, g in groups:
        row: dict[str, Any] = {
            "bucket": key,
            "n_pairs": int(len(g)),
            "n_flips": int(g["name"].nunique()),
        }
        t: dict[str, Any] = {}
        for m in FLIP_METRICS:
            on, off, d = f"mean_{m}_on", f"mean_{m}_off", f"delta_{m}"
            if d not in g.columns:
                continue
            row[f"mean_delta_{m}"] = float(g[d].mean())
            row[f"median_delta_{m}"] = float(g[d].median())
            row[f"mean_{m}_on"] = float(g[on].mean())
            row[f"mean_{m}_off"] = float(g[off].mean())
            t[f"delta_{m}_one_sample_t"] = one_sample_ttest(g[d], mu=0.0)
            t[f"{m}_welch_on_vs_off"] = welch_ttest(g[on], g[off])
            t[f"{m}_mann_whitney_on_vs_off"] = mann_whitney_u(g[on], g[off])
        summary_rows.append(row)
        tests[key] = t
    return pd.DataFrame(summary_rows), tests


def points_flip_direction_study(
    flips: pd.DataFrame,
    *,
    direction: str,
    min_days_per_bucket: int = 8,
    max_implied: float = 0.45,
    sess: requests.Session | None = None,
) -> dict[str, Any]:
    """Price every flip of one direction and test the APR / gap change.

    ``direction`` is ``\"OFF→ON\"`` (introduce) or ``\"ON→OFF\"`` (remove).

    For each flip × DTE bucket with ≥ ``min_days_per_bucket`` on *both* legs,
    take the mean implied APR, mean underlying APY and mean gap on the
    points-on maturity and the points-off maturity. The paired delta is
    points-on − points-off, so Δ implied = Δ underlying + Δ gap.

    Tests (descriptive; flips are not i.i.d.):
    - one-sample t-test of paired deltas against 0
    - Welch + Mann–Whitney comparing the maturity-bucket means on vs off
    """
    sess = sess or _session()
    if direction not in {"OFF→ON", "ON→OFF"}:
        raise ValueError(f"direction must be OFF→ON or ON→OFF; got {direction!r}")
    label = "introduce" if direction == "OFF→ON" else "remove"
    empty = {
        "ok": False,
        "direction": direction,
        "label": label,
        "error": "no flips",
        "pairs": pd.DataFrame(),
        "summary": pd.DataFrame(),
        "tests": {},
        "failures": pd.DataFrame(),
    }
    if flips is None or flips.empty or "transition" not in flips.columns:
        return empty

    subset = flips.loc[flips["transition"] == direction].copy()
    if subset.empty:
        empty["error"] = f"no {direction} flips"
        return empty

    buckets = [(14, 60, "14-60"), (60, 120, "60-120"), (120, 200, "120-200"), (200, 400, "200-400")]
    pair_rows: list[dict[str, Any]] = []
    fail_rows: list[dict[str, Any]] = []
    hist_cache: dict[tuple[int, str], pd.DataFrame] = {}

    def _hist(chain_id: int, address: str) -> pd.DataFrame:
        key = (int(chain_id), str(address).lower())
        if key not in hist_cache:
            try:
                hist_cache[key] = fetch_market_history(int(chain_id), str(address), sess=sess)
            except Exception as exc:  # noqa: BLE001
                hist_cache[key] = pd.DataFrame({"error": [str(exc)]})
            time.sleep(0.2)
        return hist_cache[key]

    for _, flip in subset.iterrows():
        chain_id = int(flip["chain_id"])
        name = str(flip["name"])
        from_exp = str(flip["from_expiry"])[:10]
        to_exp = str(flip["to_expiry"])[:10]
        from_pts = bool(flip["from_points"])
        to_pts = bool(flip["to_points"])
        h_from_raw = _hist(chain_id, str(flip["from_address"]))
        h_to_raw = _hist(chain_id, str(flip["to_address"]))
        if "error" in h_from_raw.columns:
            fail_rows.append(
                {
                    "name": name,
                    "chain_id": chain_id,
                    "from_expiry": from_exp,
                    "to_expiry": to_exp,
                    "error": f"from: {h_from_raw['error'].iloc[0]}",
                }
            )
            continue
        if "error" in h_to_raw.columns:
            fail_rows.append(
                {
                    "name": name,
                    "chain_id": chain_id,
                    "from_expiry": from_exp,
                    "to_expiry": to_exp,
                    "error": f"to: {h_to_raw['error'].iloc[0]}",
                }
            )
            continue
        h_from = _clean_flip_side_history(
            h_from_raw, expiry=from_exp, has_points=from_pts, max_implied=max_implied
        )
        h_to = _clean_flip_side_history(
            h_to_raw, expiry=to_exp, has_points=to_pts, max_implied=max_implied
        )
        # Points-on vs points-off legs (direction decides which expiry is which)
        if direction == "OFF→ON":
            h_on, h_off = h_to, h_from
            on_exp, off_exp = to_exp, from_exp
        else:
            h_on, h_off = h_from, h_to
            on_exp, off_exp = from_exp, to_exp

        n_pairs_this = 0
        for lo, hi, lab in buckets:
            on_sub = h_on[(h_on["dte"] >= lo) & (h_on["dte"] < hi)] if not h_on.empty else h_on
            off_sub = h_off[(h_off["dte"] >= lo) & (h_off["dte"] < hi)] if not h_off.empty else h_off
            if len(on_sub) < min_days_per_bucket or len(off_sub) < min_days_per_bucket:
                continue
            mean_on_i = float(on_sub["impliedApy"].mean())
            mean_off_i = float(off_sub["impliedApy"].mean())
            mean_on_g = float(on_sub["gap"].mean())
            mean_off_g = float(off_sub["gap"].mean())
            mean_on_u = float(on_sub["underlyingApy"].mean())
            mean_off_u = float(off_sub["underlyingApy"].mean())
            pair_rows.append(
                {
                    "direction": direction,
                    "name": name,
                    "chain_id": chain_id,
                    "bucket": lab,
                    "points_on_expiry": on_exp,
                    "points_off_expiry": off_exp,
                    "n_days_on": int(len(on_sub)),
                    "n_days_off": int(len(off_sub)),
                    "mean_implied_on": mean_on_i,
                    "mean_implied_off": mean_off_i,
                    "delta_implied": mean_on_i - mean_off_i,
                    "mean_underlying_on": mean_on_u,
                    "mean_underlying_off": mean_off_u,
                    "delta_underlying": mean_on_u - mean_off_u,
                    # Pendle prints 0% underlying for non-yielding tokens and during feed gaps
                    "zero_underlying_days_on": int((on_sub["underlyingApy"] == 0).sum()),
                    "zero_underlying_days_off": int((off_sub["underlyingApy"] == 0).sum()),
                    "mean_gap_on": mean_on_g,
                    "mean_gap_off": mean_off_g,
                    "delta_gap": mean_on_g - mean_off_g,
                }
            )
            n_pairs_this += 1
        if n_pairs_this == 0:
            fail_rows.append(
                {
                    "name": name,
                    "chain_id": chain_id,
                    "from_expiry": from_exp,
                    "to_expiry": to_exp,
                    "error": (
                        f"no shared DTE bucket with ≥{min_days_per_bucket} days "
                        f"(on n={len(h_on)}, off n={len(h_off)})"
                    ),
                }
            )

    pairs = pd.DataFrame(pair_rows)
    failures = pd.DataFrame(fail_rows)
    if pairs.empty:
        out = {
            "ok": False,
            "direction": direction,
            "label": label,
            "error": "no priced flip×bucket pairs",
            "n_candidate_flips": int(len(subset)),
            "n_priced_flips": 0,
            "pairs": pairs,
            "summary": pd.DataFrame(),
            "tests": {},
            "failures": failures,
        }
        cache_write(f"points_flip_{label}_study", out)
        if not failures.empty:
            cache_write_csv(f"points_flip_{label}_failures", failures)
        return out

    summary, tests = _flip_summary_and_tests(pairs)

    out = {
        "ok": True,
        "direction": direction,
        "label": label,
        "n_candidate_flips": int(len(subset)),
        "n_priced_flips": int(pairs[["name", "chain_id", "points_on_expiry"]].drop_duplicates().shape[0]),
        "n_pairs": int(len(pairs)),
        "pairs": pairs,
        "summary": summary,
        "tests": tests,
        "failures": failures,
        "caveat": (
            "Unit = flip × DTE bucket (mean over days on each leg). "
            "Delta = points-on − points-off. Flips are not i.i.d.; "
            "p-values are descriptive. Pendle flags are current listings only."
        ),
    }
    # JSON-safe cache (frames → records)
    cache_write(
        f"points_flip_{label}_study",
        {
            **{k: v for k, v in out.items() if k not in {"pairs", "summary", "failures"}},
            "pairs": pairs.to_dict(orient="records"),
            "summary": summary.to_dict(orient="records"),
            "failures": failures.to_dict(orient="records") if not failures.empty else [],
        },
    )
    cache_write_csv(f"points_flip_{label}_pairs", pairs)
    cache_write_csv(f"points_flip_{label}_summary", summary)
    if not failures.empty:
        cache_write_csv(f"points_flip_{label}_failures", failures)
    return out




def format_flip_direction_markdown(study: dict[str, Any]) -> str:
    """Human-readable Part B section for one introduce/remove study."""
    label = study.get("label", "flip")
    direction = study.get("direction", "")
    title = "Incentives introduced (OFF→ON)" if label == "introduce" else "Incentives removed (ON→OFF)"
    lines = [f"### {title}", ""]
    if not study.get("ok"):
        lines.append(f"_No priced pairs:_ {study.get('error', 'unknown')}.")
        fails = study.get("failures")
        if isinstance(fails, pd.DataFrame) and not fails.empty:
            lines.append("")
            lines.append(f"Failures: {len(fails)} flips could not be priced.")
        return "\n".join(lines)

    n_cand = study.get("n_candidate_flips")
    n_priced = study.get("n_priced_flips")
    n_pairs = study.get("n_pairs")
    lines.append(
        f"Candidate flips: **{n_cand}**. Priced: **{n_priced}** "
        f"({n_pairs} flip × DTE-bucket pairs). "
        f"Delta = points-on mean − points-off mean within the same days-to-expiry bucket."
    )
    lines.append("")
    summary = study.get("summary")
    all_tests = study.get("tests") or {}

    def _p(v):
        p = v.get("p_value_two_sided")
        return f"{p:.4f}" if p is not None else "—"

    def _sig(v):
        return "yes" if v.get("significant_5pct") else "no"

    def _row(key):
        if not isinstance(summary, pd.DataFrame) or summary.empty:
            return None
        hit = summary.loc[summary["bucket"].astype(str) == key]
        return None if hit.empty else hit.iloc[0]

    r = _row("all")
    if r is not None:
        parts = []
        for m in FLIP_METRICS:
            if f"mean_delta_{m}" in r.index and pd.notna(r[f"mean_delta_{m}"]):
                parts.append(
                    f"mean Δ {m} **{100 * float(r[f'mean_delta_{m}']):+.2f}pp** "
                    f"(median {100 * float(r[f'median_delta_{m}']):+.2f}pp)"
                )
        lines.append("**All buckets:** " + "; ".join(parts) + ".")
        if "mean_delta_underlying" in r.index and pd.notna(r["mean_delta_underlying"]):
            lines.append("")
            lines.append(
                f"Decomposition: Δ implied {100 * float(r['mean_delta_implied']):+.2f}pp = "
                f"Δ underlying {100 * float(r['mean_delta_underlying']):+.2f}pp + "
                f"Δ gap {100 * float(r['mean_delta_gap']):+.2f}pp. "
                f"Underlying averages {100 * float(r['mean_underlying_on']):.2f}% on the points-on "
                f"maturity vs {100 * float(r['mean_underlying_off']):.2f}% on the points-off maturity."
            )

    tests = all_tests.get("all") or {}
    lines.append("")
    lines.append("**Significance (unit = flip × bucket; descriptive):**")
    for m in FLIP_METRICS:
        d = tests.get(f"delta_{m}_one_sample_t") or {}
        w = tests.get(f"{m}_welch_on_vs_off") or {}
        mw = tests.get(f"{m}_mann_whitney_on_vs_off") or {}
        if not d:
            continue
        if d.get("ok"):
            lines.append(
                f"- Δ {m}: one-sample t mean **{100 * float(d['mean']):+.2f}pp**, "
                f"p = **{_p(d)}**, sig@5% = **{_sig(d)}** (n={d.get('n')}); "
                f"Welch on vs off p = **{_p(w)}**; Mann–Whitney p = **{_p(mw)}**."
            )
        else:
            lines.append(f"- Δ {m}: not available ({d.get('error', 'n/a')}).")

    rc = _row(NONZERO_UNDERLYING_KEY)
    tc = all_tests.get(NONZERO_UNDERLYING_KEY) or {}
    if r is not None and "n_pairs" in r.index:
        n_zero = int(r["n_pairs"]) - (int(rc["n_pairs"]) if rc is not None else 0)
        lines.append("")
        if n_zero == 0:
            lines.append("All pairs have a non-zero underlying print on every day.")
        elif rc is None:
            lines.append(
                f"Every pair has at least one day where Pendle prints 0% underlying; "
                f"no non-zero robustness subset."
            )
        else:
            parts = []
            for m in FLIP_METRICS:
                d = tc.get(f"delta_{m}_one_sample_t") or {}
                if d.get("ok"):
                    parts.append(
                        f"Δ {m} **{100 * float(d['mean']):+.2f}pp** (p = {_p(d)})"
                    )
            lines.append(
                f"**Robustness, non-zero underlying only:** {n_zero} of {int(r['n_pairs'])} pairs "
                f"have days where Pendle prints 0% underlying (non-yielding tokens or feed gaps), "
                f"which inflates the gap on that leg. Excluding them leaves "
                f"{int(rc['n_pairs'])} pairs: " + "; ".join(parts) + "."
            )
    if study.get("caveat"):
        lines.append("")
        lines.append(f"_{study['caveat']}_")
    return "\n".join(lines)


def load_flip_direction_study(label: str) -> dict[str, Any] | None:
    """Load a cached introduce/remove study (`label` = introduce|remove)."""
    path = CACHE_DIR / f"points_flip_{label}_study_latest.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    data = raw.get("data") or {}
    out = dict(data)
    for key in ("pairs", "summary", "failures"):
        rows = out.get(key) or []
        out[key] = pd.DataFrame(rows)
    return out


def _plottable_histories(histories: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Drop empty frames (post-filter) so iloc and plots are safe."""
    out: dict[str, pd.DataFrame] = {}
    for key, h in (histories or {}).items():
        if h is None or not isinstance(h, pd.DataFrame) or h.empty:
            continue
        if "timestamp" not in h.columns or "impliedApy" not in h.columns:
            continue
        out[key] = h
    return out


def _history_points_flag(h: pd.DataFrame) -> bool | None:
    if h is None or h.empty or "has_points" not in h.columns:
        return None
    try:
        return bool(h["has_points"].iloc[0])
    except (IndexError, TypeError, ValueError):
        return None


def _focus_histories_around_flip(
    histories: dict[str, pd.DataFrame],
    *,
    max_markets: int = 4,
) -> dict[str, pd.DataFrame]:
    """Keep maturities bracketing the latest points ON↔OFF flip (avoids spaghetti)."""
    histories = _plottable_histories(histories)
    if not histories:
        return {}
    items = sorted(histories.items(), key=lambda x: x[0])
    if len(items) <= max_markets:
        return dict(items)
    flip_j: int | None = None
    for j in range(1, len(items)):
        p0 = _history_points_flag(items[j - 1][1])
        p1 = _history_points_flag(items[j][1])
        if p0 is not None and p1 is not None and p0 != p1:
            flip_j = j
    if flip_j is None:
        return dict(items[-max_markets:])
    keep = {flip_j - 1, flip_j}
    for k in (flip_j - 2, flip_j + 1, flip_j - 3, flip_j + 2):
        if 0 <= k < len(items) and len(keep) < max_markets:
            keep.add(k)
    return dict(items[i] for i in sorted(keep))


def plot_points_flip_effect(
    detail: pd.DataFrame,
    uplift: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    *,
    name: str,
    chain_id: int,
    transitions: pd.DataFrame | None = None,
    max_maturities: int = 4,
    dte_bin_days: float = 10.0,  # unused; kept for notebook API stability
) -> None:
    """Part B inline charts: focused maturities over calendar + DTE, then bucket bars."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    title_base = f"{name} (chain {chain_id})"
    color_on = "#c45c26"
    color_off = "#2f5d8c"
    n_shown = 0
    histories = _plottable_histories(histories)
    focus = _focus_histories_around_flip(histories, max_markets=max_maturities)

    def _style_axis_dates(ax):
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(25)
            lbl.set_ha("right")

    if focus:
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        for ax, metric, ylab in (
            (axes[0], "impliedApy", "Implied APR (%)"),
            (axes[1], "gap", "Gap (pp)"),
        ):
            for expiry, h in sorted(focus.items()):
                if h.empty or metric not in h.columns:
                    continue
                pts = bool(h["has_points"].iloc[0])
                tag = "pts" if pts else "no pts"
                ax.plot(
                    h["timestamp"],
                    100 * h[metric],
                    color=color_on if pts else color_off,
                    linewidth=2.0 if pts else 1.6,
                    marker="." if len(h) < 50 else None,
                    markersize=3,
                    label=f"{expiry} ({tag})",
                )
            ax.set_ylabel(ylab)
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color="0.55", linewidth=0.7)
            ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.9)
            _style_axis_dates(ax)
        axes[1].set_xlabel("Date (UTC)")
        n_all, n_f = len(histories), len(focus)
        note = f"{n_f} maturities around latest listing flip"
        if n_f < n_all:
            note += f" (of {n_all})"
        fig.suptitle(f"{title_base} — APR over time ({note})", fontsize=11)
        fig.tight_layout()
        plt.show()
        n_shown += 1

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        for ax, metric, ylab in (
            (axes[0], "impliedApy", "Implied APR"),
            (axes[1], "gap", "Gap"),
        ):
            for expiry, h in sorted(focus.items()):
                if h.empty or metric not in h.columns:
                    continue
                pts = bool(h["has_points"].iloc[0])
                ax.plot(
                    h["dte"],
                    100 * h[metric],
                    color=color_on if pts else color_off,
                    linewidth=2.0 if pts else 1.6,
                    label=f"{expiry} {'pts' if pts else 'off'}",
                )
            ax.invert_xaxis()
            ax.set_xlabel("Days to expiry")
            ax.set_ylabel(f"{ylab} (%)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", fontsize=7, frameon=True)
        fig.suptitle(f"{title_base} — same maturities vs days to expiry", fontsize=10)
        fig.tight_layout()
        plt.show()
        n_shown += 1
    elif histories:
        print(f"{name}: no focused slice; widen max_maturities or check histories.")
    else:
        print(f"{name}: no plottable history.")

    # --- Bucket means: points vs no-points ---
    ok = detail.copy()
    if "ok" in ok.columns:
        ok = ok.loc[ok["ok"] == True]  # noqa: E712
    if not ok.empty and "bucket" in ok.columns:
        bucket_order = ["14-60", "60-120", "120-200", "200-400"]
        ok["bucket"] = pd.Categorical(ok["bucket"], categories=bucket_order, ordered=True)
        agg = (
            ok.groupby(["bucket", "has_points"], observed=False)
            .agg(mean_implied=("mean_implied", "mean"), mean_gap=("mean_gap", "mean"), n=("expiry", "nunique"))
            .reset_index()
            .dropna(subset=["bucket"])
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, col, ylab in (
            (axes[0], "mean_implied", "Mean implied APR (%)"),
            (axes[1], "mean_gap", "Mean gap (pp)"),
        ):
            buckets = [b for b in bucket_order if b in set(agg["bucket"].astype(str))]
            x = range(len(buckets))
            w = 0.36
            on_vals = []
            off_vals = []
            for b in buckets:
                sub_on = agg.loc[(agg["bucket"] == b) & (agg["has_points"] == True), col]  # noqa: E712
                sub_off = agg.loc[(agg["bucket"] == b) & (agg["has_points"] == False), col]  # noqa: E712
                on_vals.append(100 * float(sub_on.iloc[0]) if len(sub_on) else float("nan"))
                off_vals.append(100 * float(sub_off.iloc[0]) if len(sub_off) else float("nan"))
            ax.bar([i - w / 2 for i in x], on_vals, width=w, color=color_on, label="Points on")
            ax.bar([i + w / 2 for i in x], off_vals, width=w, color=color_off, label="Points off")
            ax.set_xticks(list(x))
            ax.set_xticklabels(buckets)
            ax.set_xlabel("Days-to-expiry bucket")
            ax.set_ylabel(ylab)
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend(frameon=False, fontsize=9)
        fig.suptitle(f"{title_base} — DTE-matched means", fontsize=12)
        fig.tight_layout()
        plt.show()
        n_shown += 1

    # --- 3) Uplift by bucket ---
    if uplift is not None and not uplift.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        u = uplift.copy()
        bucket_order = ["14-60", "60-120", "120-200", "200-400"]
        u["bucket"] = pd.Categorical(u["bucket"], categories=bucket_order, ordered=True)
        u = u.sort_values("bucket")
        x = range(len(u))
        w = 0.36
        ax.bar(
            [i - w / 2 for i in x],
            100 * u["implied_uplift"],
            width=w,
            color=color_on,
            label="Implied APR uplift",
        )
        ax.bar(
            [i + w / 2 for i in x],
            100 * u["gap_uplift"],
            width=w,
            color=color_off,
            label="Gap uplift",
        )
        ax.axhline(0, color="0.4", linewidth=0.9)
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(b) for b in u["bucket"]])
        ax.set_xlabel("Days-to-expiry bucket")
        ax.set_ylabel("Uplift (points − no-points), pp")
        ax.set_title(f"{title_base} — matched-maturity uplift")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        plt.show()
        n_shown += 1

    if n_shown == 0:
        print(f"{name}: nothing to plot.")


def fetch_market_history(chain_id: int, address: str, sess: requests.Session | None = None) -> pd.DataFrame:
    sess = sess or _session()
    resp = sess.get(
        f"{PENDLE_BASE}/v3/{chain_id}/markets/{address}/historical-data",
        params={"time_frame": "day"},
        timeout=90,
    )
    resp.raise_for_status()
    rows = (resp.json() or {}).get("results") or []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp")
    if "impliedApy" in df.columns and "underlyingApy" in df.columns:
        df["gap"] = df["impliedApy"] - df["underlyingApy"]
    return df


def susdai_histories(
    markets: list[dict[str, str]] | None = None,
    *,
    chain_id: int = 42161,
    sess: requests.Session | None = None,
) -> dict[str, pd.DataFrame]:
    sess = sess or _session()
    markets = markets or ARB_SUSDAI_MARKETS
    out: dict[str, pd.DataFrame] = {}
    for m in markets:
        key = f"{m['expiry']}_{m['address'][:10]}"
        try:
            df = fetch_market_history(chain_id, m["address"], sess=sess)
            df["market"] = m["address"].lower()
            df["expiry"] = m["expiry"]
            df["status"] = m.get("status")
            if "timestamp" in df.columns:
                expiry = datetime.fromisoformat(m["expiry"]).replace(tzinfo=timezone.utc)
                df["days_to_expiry"] = (expiry - df["timestamp"]).dt.total_seconds() / 86400.0
            out[key] = df
            cache_write_csv(f"susdai_hist_{m['expiry']}", df)
            time.sleep(0.2)
        except Exception as exc:  # noqa: BLE001
            out[key] = pd.DataFrame({"error": [str(exc)], "market": [m["address"]], "expiry": [m["expiry"]]})
    cache_write(
        "susdai_markets_meta",
        markets,
        meta={"chain_id": chain_id, "n": len(markets)},
    )
    return out


def entry_timing_table(
    hist: pd.DataFrame,
    *,
    min_dte: float = 14.0,
    labels: dict[str, float] | None = None,
) -> pd.DataFrame:
    """For each history, summarize implied APY / gap by days-to-expiry buckets (entry timing).

    Near-expiry days are noisy — drop DTE < min_dte.
    """
    if hist.empty or "days_to_expiry" not in hist.columns:
        return pd.DataFrame()
    d = hist.dropna(subset=["impliedApy"]).copy()
    d = d[d["days_to_expiry"] >= min_dte]
    if d.empty:
        return pd.DataFrame()
    labels = labels or {
        "far (>120d)": 120,
        "mid (60-120d)": 60,
        "near (14-60d)": 14,
    }
    # assign bucket by descending thresholds
    def bucket(dte: float) -> str:
        if dte > 120:
            return "far (>120d)"
        if dte > 60:
            return "mid (60-120d)"
        return "near (14-60d)"

    d["bucket"] = d["days_to_expiry"].map(bucket)
    aggs: dict[str, tuple[str, str]] = {
        "n": ("impliedApy", "count"),
        "mean_implied": ("impliedApy", "mean"),
        "median_implied": ("impliedApy", "median"),
        "mean_underlying": ("underlyingApy", "mean"),
    }
    if "gap" in d.columns:
        aggs["mean_gap"] = ("gap", "mean")
    g = d.groupby("bucket", sort=False).agg(**aggs).reset_index()
    order = ["far (>120d)", "mid (60-120d)", "near (14-60d)"]
    g["bucket"] = pd.Categorical(g["bucket"], categories=order, ordered=True)
    return g.sort_values("bucket")


def clean_rate_history(
    hist: pd.DataFrame,
    *,
    min_dte: float = 14.0,
    max_implied: float = 0.50,
) -> pd.DataFrame:
    """Drop near-expiry noise and absurd implied spikes for charts / summaries."""
    if hist.empty:
        return hist.copy()
    d = hist.copy()
    if "days_to_expiry" in d.columns:
        d = d[d["days_to_expiry"] >= min_dte]
    if "impliedApy" in d.columns:
        d = d[d["impliedApy"].notna() & (d["impliedApy"] <= max_implied) & (d["impliedApy"] > -0.5)]
    return d.reset_index(drop=True)


def _format_date_axis(ax, ts: pd.Series | None = None) -> None:
    """Force readable calendar date ticks on a time-series axis."""
    import matplotlib.dates as mdates

    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    formatter = mdates.ConciseDateFormatter(locator)
    # Prefer explicit YYYY-MM-DD style labels (clearer in memo screenshots)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")
        label.set_fontsize(8)
    ax.set_xlabel("Date")
    if ts is not None and len(ts) > 0:
        tmin = pd.to_datetime(ts.min())
        tmax = pd.to_datetime(ts.max())
        # small padding so first/last labels aren't clipped
        if pd.notna(tmin) and pd.notna(tmax) and tmin != tmax:
            pad = (tmax - tmin) * 0.02
            ax.set_xlim(tmin - pad, tmax + pad)


def plot_susdai_apr_history(
    histories: dict[str, pd.DataFrame],
    *,
    highlight_expiry: str = "2027-02-25",
    out_dir: Path | None = None,
    min_dte: float = 14.0,
    max_implied: float = 0.50,
) -> dict[str, Path]:
    """Charts: (1) highlight market APR path (2) all sUSDai maturities grid.

    Saves PNGs under data/backtest/ and returns paths.
    """
    import matplotlib.pyplot as plt

    out_dir = out_dir or CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # --- Highlight (current trade) ---
    highlight_df = None
    highlight_key = None
    for key, df in histories.items():
        if df.empty or "error" in df.columns:
            continue
        if str(df.get("expiry", pd.Series([None])).iloc[0]) == highlight_expiry:
            highlight_df = clean_rate_history(df, min_dte=min_dte, max_implied=max_implied)
            highlight_key = key
            break

    if highlight_df is not None and not highlight_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ts = pd.to_datetime(highlight_df["timestamp"], utc=True).dt.tz_localize(None)
        ax.plot(
            ts,
            highlight_df["impliedApy"] * 100,
            label="Implied APY (PT fixed rate)",
            color="#1f4e79",
            lw=2,
        )
        if "underlyingApy" in highlight_df.columns:
            ax.plot(
                ts,
                highlight_df["underlyingApy"] * 100,
                label="Underlying APY (sUSDai)",
                color="#6b8f71",
                lw=1.5,
            )
        if "gap" in highlight_df.columns:
            ax.fill_between(
                ts,
                highlight_df["underlyingApy"] * 100,
                highlight_df["impliedApy"] * 100,
                alpha=0.15,
                color="#1f4e79",
                label="Gap",
            )
        d0, d1 = ts.min().strftime("%Y-%m-%d"), ts.max().strftime("%Y-%m-%d")
        ax.set_title(
            f"PT-sUSDai {highlight_expiry} — fixed APR vs underlying\n{d0} → {d1}"
        )
        ax.set_ylabel("%")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        _format_date_axis(ax, ts)
        fig.tight_layout()
        p = out_dir / f"apr_history_{highlight_expiry}.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["highlight"] = p

    # --- Grid of all maturities ---
    valid = []
    for key, df in histories.items():
        if df.empty or "error" in df.columns:
            continue
        c = clean_rate_history(df, min_dte=min_dte, max_implied=max_implied)
        if c.empty:
            continue
        valid.append((str(c["expiry"].iloc[0]), c))
    valid.sort(key=lambda x: x[0])

    if valid:
        n = len(valid)
        ncols = 2
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.0 * nrows), sharey=False)
        axes_flat = list(axes.flatten()) if n > 1 else [axes]
        for ax in axes_flat[n:]:
            ax.set_visible(False)
        for ax, (expiry, c) in zip(axes_flat, valid):
            ts = pd.to_datetime(c["timestamp"], utc=True).dt.tz_localize(None)
            ax.plot(ts, c["impliedApy"] * 100, color="#1f4e79", lw=1.6, label="Implied")
            if "underlyingApy" in c.columns:
                ax.plot(ts, c["underlyingApy"] * 100, color="#6b8f71", lw=1.2, label="Underlying")
            status = c["status"].iloc[0] if "status" in c.columns else ""
            d0, d1 = ts.min().strftime("%Y-%m-%d"), ts.max().strftime("%Y-%m-%d")
            ax.set_title(f"sUSDai PT exp {expiry} ({status})\n{d0} → {d1}", fontsize=10)
            ax.set_ylabel("%")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", fontsize=8)
            _format_date_axis(ax, ts)
        fig.suptitle("PT-sUSDai — implied vs underlying APR by maturity", y=1.01, fontsize=13)
        fig.tight_layout()
        p = out_dir / "apr_history_all_susdai.png"
        fig.savefig(p, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths["all"] = p

    # --- Overlay implied APY vs days-to-expiry (performance / timing view) ---
    if valid:
        fig, ax = plt.subplots(figsize=(10, 5))
        date_spans = []
        for expiry, c in valid:
            if "days_to_expiry" not in c.columns:
                continue
            ts = pd.to_datetime(c["timestamp"], utc=True).dt.tz_localize(None)
            d0, d1 = ts.min().strftime("%Y-%m-%d"), ts.max().strftime("%Y-%m-%d")
            date_spans.append(f"{expiry}: {d0}→{d1}")
            ax.plot(
                c["days_to_expiry"],
                c["impliedApy"] * 100,
                lw=1.4,
                label=f"{expiry} ({d0}→{d1})",
                alpha=0.85,
            )
        ax.invert_xaxis()  # time to maturity decreases toward expiry
        ax.set_xlabel("Days to expiry")
        ax.set_ylabel("Implied APY %")
        ax.set_title("PT-sUSDai implied APR vs days-to-expiry (all maturities)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=7, title="Expiry (sample dates)")
        fig.tight_layout()
        p = out_dir / "apr_vs_dte_all_susdai.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["vs_dte"] = p

    return paths


def _clean_history_frame(
    df: pd.DataFrame,
    *,
    min_dte: float,
    max_implied: float,
) -> pd.DataFrame:
    c = clean_rate_history(df, min_dte=min_dte, max_implied=max_implied)
    if c.empty or "timestamp" not in c.columns:
        return c
    out = c.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out.sort_values("timestamp").reset_index(drop=True)


def _rate_window(df: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    sub = df.loc[mask]
    if sub.empty:
        return {"n": 0}
    return {
        "n": int(len(sub)),
        "start": sub["timestamp"].iloc[0],
        "end": sub["timestamp"].iloc[-1],
        "mean_implied": float(sub["impliedApy"].mean()),
        "mean_underlying": float(sub["underlyingApy"].mean()),
        "mean_gap": float(sub["gap"].mean()),
        "last_implied": float(sub["impliedApy"].iloc[-1]),
        "last_underlying": float(sub["underlyingApy"].iloc[-1]),
        "last_gap": float(sub["gap"].iloc[-1]),
    }


def _pct(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{100 * x:.{digits}f}"


def _pp(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{100 * x:.{digits}f}"


def _day(ts: Any) -> str:
    if ts is None or pd.isna(ts):
        return "—"
    return pd.Timestamp(ts).strftime("%-d %b %Y")


def _negative_gap_sentence(feb: pd.DataFrame) -> str:
    """Describe the longest run of days where the PT yields less than the vault."""
    if feb.empty or "gap" not in feb.columns:
        return ""
    neg = feb["gap"] < 0
    if not neg.any():
        return ""
    runs: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(neg.tolist()):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(feb) - 1))
    a, b = max(runs, key=lambda ab: ab[1] - ab[0])
    if b - a + 1 < 3:
        return ""
    sub = feb.iloc[a : b + 1]
    n_days = b - a + 1
    return (
        f"From {_day(sub['timestamp'].iloc[0])} to {_day(sub['timestamp'].iloc[-1])} "
        f"the gap is negative: implied averages {_pct(float(sub['impliedApy'].mean()))}% "
        f"while the vault yield averages {_pct(float(sub['underlyingApy'].mean()))}%. "
        f"For those {n_days} days the floating yield sits above the locked APR."
    )


def plot_susdai_premium_gap(
    histories: dict[str, pd.DataFrame],
    *,
    highlight_expiry: str = "2027-02-25",
    handoff: str = "2026-10-15",
    out_dir: Path | None = None,
    min_dte: float = 14.0,
    max_implied: float = 0.50,
) -> dict[str, Any]:
    """Chart the locked APR and the gap, and write the reading from the tape.

    The gap is impliedApy − underlyingApy: the premium for holding the PT
    instead of sUSDai. Days inside `min_dte` and implied above `max_implied`
    are dropped, matching the other 03b charts.

    `handoff` is the calendar date Allo Season 3 started (Season 2 stopped
    accruing at 23:59 UTC the day before). It is a reference line, not a
    fitted break.
    """
    import matplotlib.pyplot as plt

    out_dir = out_dir or CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    handoff_ts = pd.Timestamp(handoff, tz="UTC")
    paths: dict[str, Path] = {}

    frames: list[tuple[str, pd.DataFrame]] = []
    highlight: pd.DataFrame | None = None
    for df in histories.values():
        if df.empty or "error" in df.columns or "expiry" not in df.columns:
            continue
        c = _clean_history_frame(df, min_dte=min_dte, max_implied=max_implied)
        if c.empty or "gap" not in c.columns:
            continue
        expiry = str(c["expiry"].iloc[0])
        frames.append((expiry, c))
        if expiry == highlight_expiry:
            highlight = c
    frames.sort(key=lambda x: x[0])

    maturity_rows: list[dict[str, Any]] = []
    for expiry, c in frames:
        maturity_rows.append(
            {
                "expiry": expiry,
                "n_days": int(len(c)),
                "start": c["timestamp"].iloc[0],
                "end": c["timestamp"].iloc[-1],
                "mean_implied": float(c["impliedApy"].mean()),
                "mean_underlying": float(c["underlyingApy"].mean()),
                "mean_gap": float(c["gap"].mean()),
                "pct_days_gap_ge_2pp": float((c["gap"] >= 0.02).mean()),
            }
        )
    maturities = pd.DataFrame(maturity_rows)

    if not maturities.empty:
        fig, ax = plt.subplots(figsize=(11, 4.8))
        x = range(len(maturities))
        und = maturities["mean_underlying"] * 100
        gap = maturities["mean_gap"] * 100
        ax.bar(list(x), und, color="#6b8f71", label="sUSDai floating yield", width=0.72)
        ax.bar(
            list(x),
            gap,
            bottom=und,
            color="#c47b2b",
            label="Gap (premium over sUSDai)",
            width=0.72,
        )
        for i, (u, g) in enumerate(zip(und, gap)):
            ax.text(i, u + g + 0.35, f"{u + g:.1f}%", ha="center", va="bottom", fontsize=8, color="#1f4e79")
        labels = [
            f"{e}\nn={n}"
            for e, n in zip(maturities["expiry"], maturities["n_days"])
        ]
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Mean APR (%)  =  yield + gap")
        ax.set_title("PT-sUSDai — fixed APR split into vault yield and premium, by maturity")
        ax.set_ylim(0, float((und + gap).max()) + 4)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        p = out_dir / "apr_premium_gap_by_maturity.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["by_maturity"] = p

    windows = pd.DataFrame()
    if highlight is not None and not highlight.empty:
        dec_start = pd.Timestamp("2026-12-01", tz="UTC")
        fortnight_end = handoff_ts + pd.Timedelta(days=16)  # 15 Oct through 31 Oct
        specs = [
            ("Through 14 Oct 2026", highlight["timestamp"] < handoff_ts),
            ("15–31 Oct 2026", (highlight["timestamp"] >= handoff_ts) & (highlight["timestamp"] <= fortnight_end)),
            ("December", highlight["timestamp"] >= dec_start),
        ]
        rows = []
        for label, mask in specs:
            stats = _rate_window(highlight, mask)
            stats["window"] = label
            rows.append(stats)
        last = highlight.iloc[-1]
        rows.append(
            {
                "window": "Latest day",
                "n": 1,
                "start": last["timestamp"],
                "end": last["timestamp"],
                "mean_implied": float(last["impliedApy"]),
                "mean_underlying": float(last["underlyingApy"]),
                "mean_gap": float(last["gap"]),
                "last_implied": float(last["impliedApy"]),
                "last_underlying": float(last["underlyingApy"]),
                "last_gap": float(last["gap"]),
            }
        )
        windows = pd.DataFrame(rows)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
        ts = highlight["timestamp"].dt.tz_localize(None)
        handoff_naive = handoff_ts.tz_localize(None)
        ax1.plot(ts, highlight["impliedApy"] * 100, color="#1f4e79", lw=2, label="Implied APR (locked PT rate)")
        ax1.plot(ts, highlight["underlyingApy"] * 100, color="#6b8f71", lw=1.5, label="sUSDai floating yield")
        ax1.axvline(handoff_naive, color="#8c4a3a", lw=1, ls="--", label="15 Oct 2026  Season 3 starts")
        ax1.set_ylabel("%")
        ax1.set_title(f"PT-sUSDai {highlight_expiry} — locked APR and the premium over sUSDai")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", fontsize=8)

        ax2.plot(ts, highlight["gap"] * 100, color="#c47b2b", lw=2, label="Gap (implied − sUSDai yield)")
        ax2.axhline(2.0, color="#1f4e79", lw=0.8, ls=":", label="2pp")
        ax2.axhline(0.0, color="0.5", lw=0.6)
        ax2.axvline(handoff_naive, color="#8c4a3a", lw=1, ls="--")
        ax2.set_ylabel("Gap (percentage points)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best", fontsize=8)
        _format_date_axis(ax2, ts)
        fig.tight_layout()
        p = out_dir / f"apr_premium_gap_{highlight_expiry}.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["path"] = p

    note = _premium_gap_note(maturities, windows, highlight, handoff=handoff)
    return {"paths": paths, "note": note, "windows": windows, "maturities": maturities}


def _premium_gap_note(
    maturities: pd.DataFrame,
    windows: pd.DataFrame,
    highlight: pd.DataFrame | None,
    *,
    handoff: str,
) -> str:
    lines: list[str] = ["### Note — what the APR and the gap are doing", ""]
    lines.append(
        "The gap is the premium over holding sUSDai: locked PT APR minus the vault’s floating yield. "
        "A move in the locked APR is the move in the vault yield plus the move in this premium."
    )
    lines.append("")
    if maturities.empty:
        lines.append("No cleaned sUSDai history was available for the maturity split.")
        return "\n".join(lines)

    def row(expiry: str) -> pd.Series | None:
        hit = maturities.loc[maturities["expiry"] == expiry]
        return None if hit.empty else hit.iloc[0]

    first = maturities.iloc[0]
    second = maturities.iloc[1] if len(maturities) > 1 else None
    later = maturities.loc[maturities["expiry"] >= "2026-06-18"]
    later_gap_lo = float(later["mean_gap"].min()) if not later.empty else float("nan")
    later_gap_hi = float(later["mean_gap"].max()) if not later.empty else float("nan")
    later_und_lo = float(later["mean_underlying"].min()) if not later.empty else float("nan")
    later_und_hi = float(later["mean_underlying"].max()) if not later.empty else float("nan")
    second_clause = " and then"
    if second is not None and str(second["expiry"]) < "2026-06-18":
        second_clause = (
            f" to {_pp(float(second['mean_gap']))} percentage points on the {second['expiry']} market, and then"
        )
    lines.append(
        f"Across maturities, the vault yield goes from {_pct(float(first['mean_underlying']))}% "
        f"on the {first['expiry']} market into a {_pct(later_und_lo, 1)}–{_pct(later_und_hi, 1)}% range "
        f"from the June 2026 maturity onward. The gap goes from {_pp(float(first['mean_gap']))} percentage points "
        f"on that first market{second_clause} sits between {_pp(later_gap_lo, 1)} and "
        f"{_pp(later_gap_hi, 1)} percentage points from June 2026 onward. "
        f"The lower fixed APR on those later markets is that premium closing. "
        f"The stack on the maturity chart is the mean locked APR; the green part is sUSDai’s own yield "
        f"and the amber part is the premium."
    )
    june = row("2027-06-24")
    if june is not None:
        lines.append("")
        lines.append(
            f"The 24 Jun 2027 maturity averages {_pct(float(june['mean_implied']))}% implied "
            f"on a {_pct(float(june['mean_underlying']))}% vault yield, so the gap is "
            f"{_pp(float(june['mean_gap']))} percentage points. "
            f"Its history starts {_day(june['start'])}, after the 15 Oct 2026 season handoff, "
            f"and the lower fixed rate is a thinner premium on the longer tenor. "
            f"The gap is at least 2 percentage points on {_pct(float(june['pct_days_gap_ge_2pp']), 0)}% of its days."
        )
    lines.append("")
    if windows.empty:
        lines.append(f"The {handoff} market path was not in this pull.")
        return "\n".join(lines)

    by_label = {r["window"]: r for _, r in windows.iterrows()}
    pre = by_label.get("Through 14 Oct 2026", {})
    fortnight = by_label.get("15–31 Oct 2026", {})
    december = by_label.get("December", {})
    latest = by_label.get("Latest day", {})
    open_sentence = ""
    if highlight is not None and not highlight.empty:
        first_day = highlight.iloc[0]
        settled = highlight.loc[highlight["underlyingApy"] >= 0.06]
        if not settled.empty and float(first_day["underlyingApy"]) < 0.06:
            s = settled.iloc[0]
            open_sentence = (
                f"On the first print, {_day(first_day['timestamp'])}, the vault yield is "
                f"{_pct(float(first_day['underlyingApy']))}% and the gap is "
                f"{_pp(float(first_day['gap']))} percentage points. "
                f"By {_day(s['timestamp'])} the vault yield is {_pct(float(s['underlyingApy']))}% "
                f"and the gap is {_pp(float(s['gap']))} percentage points. "
                f"The wide gap in that opening week is the vault yield ramping up to its running level."
            )
    if open_sentence:
        lines.append(open_sentence)
        lines.append("")
    lines.append(
        "On the 25 Feb 2027 market the premium widens after the season handoff. "
        "Allo Season 2 stopped accruing at 23:59 UTC on 14 Oct 2026. Season 3 started at midnight, "
        "runs through 14 Apr 2027, and still pays points on Pendle YT, including 10x on locked YT "
        "of this expiry (USD.AI, “Allo Game: Flatiron Ends, Metropolitan Begins,” 14 Oct 2026). "
        f"Through 14 Oct this market averages {_pct(pre.get('mean_implied'))}% implied, "
        f"{_pct(pre.get('mean_underlying'))}% underlying, and a {_pp(pre.get('mean_gap'))} percentage point gap "
        f"({int(pre.get('n') or 0)} days). "
        f"From 15 to 31 Oct implied averages {_pct(fortnight.get('mean_implied'))}% and the vault yield "
        f"{_pct(fortnight.get('mean_underlying'))}%, so the gap averages {_pp(fortnight.get('mean_gap'))} "
        f"percentage points. The softer fixed rate in that fortnight is a lower vault yield, with a wider premium. "
        f"In December implied averages {_pct(december.get('mean_implied'))}% against a "
        f"{_pct(december.get('mean_underlying'))}% vault yield, a {_pp(december.get('mean_gap'))} percentage point gap. "
        f"The latest print, {_day(latest.get('end'))}, is {_pct(latest.get('mean_implied'))}% implied "
        f"and a {_pp(latest.get('mean_gap'))} percentage point gap over "
        f"{_pct(latest.get('mean_underlying'))}%. "
        "The richer fixed rate is a wider premium over a vault yield still near 7%."
    )
    if highlight is not None:
        spell = _negative_gap_sentence(highlight)
        if spell:
            lines.append("")
            lines.append(spell)
    lines.append("")
    lines.append(
        "The entry score further down is this gap divided by the 14-day volatility of changes in the fixed rate. "
        "A wider premium can still score lower when the fixed rate is noisy. "
        "Points are in 06a. Credit is in 04b. These charts are entry marks."
    )
    return "\n".join(lines)


def performance_summary(
    histories: dict[str, pd.DataFrame],
    *,
    min_dte: float = 14.0,
    max_implied: float = 0.50,
    entry_dtes: tuple[float, ...] = (120, 90, 60, 45, 30),
) -> pd.DataFrame:
    """One row per sUSDai market: rate stats + HTM proxy at entry DTEs."""
    rows: list[dict[str, Any]] = []
    for key, df in histories.items():
        if df.empty or "error" in df.columns:
            rows.append(
                {
                    "market_key": key,
                    "ok": False,
                    "error": df["error"].iloc[0] if not df.empty and "error" in df.columns else "empty",
                }
            )
            continue
        c = clean_rate_history(df, min_dte=min_dte, max_implied=max_implied)
        expiry = str(df["expiry"].iloc[0])
        status = df["status"].iloc[0] if "status" in df.columns else None
        row: dict[str, Any] = {
            "expiry": expiry,
            "status": status,
            "ok": True,
            "n_days": int(len(c)),
            "mean_implied_apy": float(c["impliedApy"].mean()) if not c.empty else None,
            "median_implied_apy": float(c["impliedApy"].median()) if not c.empty else None,
            "last_implied_apy": float(c["impliedApy"].iloc[-1]) if not c.empty else None,
            "mean_underlying_apy": float(c["underlyingApy"].mean()) if not c.empty and "underlyingApy" in c else None,
            "mean_gap": float(c["gap"].mean()) if not c.empty and "gap" in c else None,
            "pct_days_gap_ge_2pp": float((c["gap"] >= 0.02).mean()) if not c.empty and "gap" in c else None,
            "address": df["market"].iloc[0] if "market" in df.columns else None,
        }
        for dte in entry_dtes:
            prox = htm_proxy_from_history(df, entry_dte=dte)
            row[f"htm_proxy_implied@{int(dte)}d"] = (
                prox.get("mean_implied_apy") if prox.get("ok") else None
            )
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        cache_write_csv("susdai_performance_summary", out)
    return out


def htm_proxy_from_history(hist: pd.DataFrame, *, entry_dte: float = 90.0, window: int = 5) -> dict[str, Any]:
    """Crude HTM proxy: take implied APY near `entry_dte` as the locked fixed rate.

    Realized HTM needs entry PT price + clean redeem; implied APY at entry is the
    market's then-fixed rate. Use as performance *proxy*, not audited NAV P&L.
    """
    if hist.empty or "days_to_expiry" not in hist.columns:
        return {"ok": False, "error": "no history"}
    d = hist.dropna(subset=["impliedApy", "days_to_expiry"]).copy()
    d = d[d["days_to_expiry"] >= 7]
    if d.empty:
        return {"ok": False, "error": "no rows after DTE filter"}
    # rows closest to target entry DTE
    d["abs_err"] = (d["days_to_expiry"] - entry_dte).abs()
    near = d.nsmallest(window, "abs_err")
    return {
        "ok": True,
        "entry_dte_target": entry_dte,
        "n_obs": int(len(near)),
        "mean_dte": float(near["days_to_expiry"].mean()),
        "mean_implied_apy": float(near["impliedApy"].mean()),
        "mean_underlying_apy": float(near["underlyingApy"].mean()) if "underlyingApy" in near else None,
        "mean_gap": float(near["gap"].mean()) if "gap" in near else None,
        "timestamps": near["timestamp"].astype(str).tolist(),
    }


def _dte_bucket(dte: float) -> str:
    if dte > 120:
        return "far (>120d)"
    if dte > 90:
        return "90-120d"
    if dte > 60:
        return "60-90d"
    if dte > 45:
        return "45-60d"
    if dte > 30:
        return "30-45d"
    return "near (14-30d)"


def risk_adjusted_entry(
    histories: dict[str, pd.DataFrame],
    *,
    min_dte: float = 14.0,
    max_implied: float = 0.50,
    roll_window: int = 14,
    highlight_expiry: str = "2027-02-25",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Best risk-adjusted PT entry from history.

    Score (per day):
        excess = gap = impliedApy − underlyingApy
        vol = rolling std of daily Δ(impliedApy) over `roll_window` days (within each market)
        risk_adjusted = excess / vol   (high when premium is rich vs rate noise)

    Also pools all maturities by DTE bucket:
        bucket_IR = mean(gap) / std(gap)   within bucket

    Returns tables + chart paths. Not dollar Sharpe; rate-space proxy only.
    """
    import matplotlib.pyplot as plt

    out_dir = out_dir or CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    pooled_parts: list[pd.DataFrame] = []
    highlight_scored: pd.DataFrame | None = None

    for key, df in histories.items():
        if df.empty or "error" in df.columns:
            continue
        c = clean_rate_history(df, min_dte=min_dte, max_implied=max_implied)
        if c.empty or "gap" not in c.columns or "days_to_expiry" not in c.columns:
            continue
        c = c.sort_values("timestamp").copy()
        c["d_implied"] = c["impliedApy"].diff()
        c["roll_vol"] = c["d_implied"].rolling(roll_window, min_periods=max(5, roll_window // 2)).std()
        # Floor at this market's median vol so ultra-quiet days do not dominate the ranking
        med_vol = float(c["roll_vol"].median()) if c["roll_vol"].notna().any() else 0.0005
        vol_floor = max(med_vol, 0.0005)  # at least ~5bp daily
        c["roll_vol_f"] = c["roll_vol"].clip(lower=vol_floor)
        c["risk_adjusted"] = c["gap"] / c["roll_vol_f"]
        c["dte_bucket"] = c["days_to_expiry"].map(_dte_bucket)
        c["market_key"] = key
        pooled_parts.append(c)
        if str(c["expiry"].iloc[0]) == highlight_expiry:
            highlight_scored = c

    if not pooled_parts:
        return {"ok": False, "error": "no clean histories"}

    pooled = pd.concat(pooled_parts, ignore_index=True)

    # --- By DTE bucket (pooled across maturities) ---
    bucket_rows = []
    order = ["far (>120d)", "90-120d", "60-90d", "45-60d", "30-45d", "near (14-30d)"]
    for bucket in order:
        sub = pooled.loc[pooled["dte_bucket"] == bucket, "gap"].dropna()
        if len(sub) < 8:
            continue
        mean_g = float(sub.mean())
        std_g = float(sub.std(ddof=1))
        ir = mean_g / std_g if std_g > 0 else None
        bucket_rows.append(
            {
                "dte_bucket": bucket,
                "n_days": int(len(sub)),
                "mean_gap": mean_g,
                "std_gap": std_g,
                "risk_adjusted_IR": ir,
                "mean_implied": float(
                    pooled.loc[pooled["dte_bucket"] == bucket, "impliedApy"].mean()
                ),
                "median_implied": float(
                    pooled.loc[pooled["dte_bucket"] == bucket, "impliedApy"].median()
                ),
            }
        )
    by_bucket = pd.DataFrame(bucket_rows)
    if not by_bucket.empty and by_bucket["risk_adjusted_IR"].notna().any():
        best_bucket_row = by_bucket.loc[by_bucket["risk_adjusted_IR"].idxmax()]
        best_bucket = str(best_bucket_row["dte_bucket"])
    else:
        best_bucket_row = None
        best_bucket = None

    # --- Highlight market: best calendar windows ---
    best_day = None
    now_score = None
    if highlight_scored is not None and highlight_scored["risk_adjusted"].notna().any():
        hs = highlight_scored.dropna(subset=["risk_adjusted"])
        best_idx = hs["risk_adjusted"].idxmax()
        best_day = hs.loc[best_idx]
        now_score = hs.iloc[-1]
        # top decile windows
        q90 = float(hs["risk_adjusted"].quantile(0.90))
        top = hs[hs["risk_adjusted"] >= q90]

    # Chart: risk-adjusted score vs DTE (pooled scatter + bucket means)
    paths: dict[str, Path] = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    sample = pooled.dropna(subset=["risk_adjusted", "days_to_expiry"])
    if len(sample) > 2000:
        sample = sample.sample(2000, random_state=0)
    ax.scatter(
        sample["days_to_expiry"],
        sample["risk_adjusted"],
        s=8,
        alpha=0.25,
        color="#1f4e79",
    )
    if not by_bucket.empty:
        # plot bucket IR as horizontal reference via twin? skip — annotate best
        pass
    ax.invert_xaxis()
    ax.set_xlabel("Days to expiry")
    ax.set_ylabel("Risk-adjusted score (gap / roll vol)")
    ax.set_title("Pooled sUSDai PT — score vs DTE")
    ax.grid(True, alpha=0.3)
    if best_bucket:
        ax.annotate(
            f"Best bucket: {best_bucket}",
            xy=(0.02, 0.98),
            xycoords="axes fraction",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    ax2 = axes[1]
    if not by_bucket.empty:
        ax2.bar(
            by_bucket["dte_bucket"],
            by_bucket["risk_adjusted_IR"] * 100,  # scale for display? keep raw
            color="#1f4e79",
            alpha=0.85,
        )
        ax2.set_ylabel("IR = mean(gap) / std(gap)")
        ax2.set_title("Risk-adjusted entry by DTE bucket (pooled)")
        ax2.tick_params(axis="x", rotation=30)
        ax2.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = out_dir / "risk_adjusted_entry_buckets.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    paths["buckets"] = p1

    if highlight_scored is not None and highlight_scored["risk_adjusted"].notna().any():
        fig, ax = plt.subplots(figsize=(10, 4.8))
        hs = highlight_scored.dropna(subset=["risk_adjusted"]).copy()
        ts = pd.to_datetime(hs["timestamp"], utc=True).dt.tz_localize(None)
        ax.plot(ts, hs["risk_adjusted"], color="#1f4e79", lw=1.6, label="Risk-adjusted score")
        ax.set_ylabel("Gap / roll vol")
        ax2 = ax.twinx()
        ax2.plot(
            ts,
            hs["impliedApy"] * 100,
            color="#c47a2c",
            lw=1.2,
            alpha=0.85,
            label="Implied APY %",
        )
        ax2.set_ylabel("Implied APY %")
        if best_day is not None:
            best_ts = pd.to_datetime(best_day["timestamp"], utc=True).tz_localize(None)
            ax.axvline(best_ts, color="crimson", ls="--", lw=1, label="Best score day")
        d0, d1 = ts.min().strftime("%Y-%m-%d"), ts.max().strftime("%Y-%m-%d")
        ax.set_title(
            f"PT-sUSDai {highlight_expiry} — risk-adjusted entry score\n{d0} → {d1}"
        )
        ax.grid(True, alpha=0.3)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
        _format_date_axis(ax, ts)
        fig.tight_layout()
        p2 = out_dir / f"risk_adjusted_entry_{highlight_expiry}.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)
        paths["highlight"] = p2

    # Verdict text pieces
    recommendation = {
        "best_dte_bucket": best_bucket,
        "best_bucket_stats": None if best_bucket_row is None else best_bucket_row.to_dict(),
        "highlight_best_day": None
        if best_day is None
        else {
            "timestamp": str(best_day["timestamp"]),
            "days_to_expiry": float(best_day["days_to_expiry"]),
            "implied_apy": float(best_day["impliedApy"]),
            "gap": float(best_day["gap"]),
            "risk_adjusted": float(best_day["risk_adjusted"]),
        },
        "highlight_latest": None
        if now_score is None
        else {
            "timestamp": str(now_score["timestamp"]),
            "days_to_expiry": float(now_score["days_to_expiry"]),
            "implied_apy": float(now_score["impliedApy"]),
            "gap": float(now_score["gap"]),
            "risk_adjusted": float(now_score["risk_adjusted"])
            if pd.notna(now_score.get("risk_adjusted"))
            else None,
        },
        "definition": (
            f"Daily score = gap / {roll_window}d rolling std of Δ(implied). "
            "Bucket IR = mean(gap)/std(gap) pooled across sUSDai maturities. "
            "Best entry = highest score / IR — rich premium vs noisy rate moves."
        ),
    }

    cache_write_csv("risk_adjusted_by_bucket", by_bucket)
    if highlight_scored is not None:
        cache_write_csv(
            f"risk_adjusted_daily_{highlight_expiry}",
            highlight_scored[
                [
                    "timestamp",
                    "days_to_expiry",
                    "impliedApy",
                    "underlyingApy",
                    "gap",
                    "roll_vol",
                    "risk_adjusted",
                    "dte_bucket",
                ]
            ],
        )
    cache_write("risk_adjusted_entry_verdict", recommendation)

    per_market = best_entry_drawdown_and_returns(
        histories,
        min_dte=min_dte,
        max_implied=max_implied,
        roll_window=roll_window,
    )

    return {
        "ok": True,
        "by_bucket": by_bucket,
        "recommendation": recommendation,
        "paths": paths,
        "pooled_n": int(len(pooled)),
        "per_market": per_market,
    }


def _pt_mark(implied: float, dte: float) -> float:
    """PT price vs par from implied APY and days-to-expiry."""
    if implied is None or dte is None or dte <= 0 or implied <= -0.999:
        return float("nan")
    return float((1.0 + float(implied)) ** (-float(dte) / 365.0))


def best_entry_drawdown_and_returns(
    histories: dict[str, pd.DataFrame],
    *,
    min_dte: float = 14.0,
    max_implied: float = 0.50,
    roll_window: int = 14,
) -> pd.DataFrame:
    """For each sUSDai market: at best risk-adjusted entry day, report MDD, RoC, APR.

    - Entry = day with highest gap / floored rolling vol (same score as risk_adjusted_entry)
    - Max drawdown = min(mark_t / mark_entry - 1) for t ≥ entry while DTE ≥ 7
      (mark from implied APY path)
    - RoC to maturity (if HTM at entry mark) = 1/P_entry - 1
    - Locked APR = (1/P_entry)^(365/dte) - 1  (= entry implied APY under this mark model)
    """
    rows: list[dict[str, Any]] = []
    for key, df in histories.items():
        if df.empty or "error" in df.columns:
            rows.append({"market_key": key, "ok": False, "error": "no history"})
            continue
        c = clean_rate_history(df, min_dte=min_dte, max_implied=max_implied)
        c = c.sort_values("timestamp").reset_index(drop=True)
        if c.empty or "gap" not in c.columns:
            rows.append({"market_key": key, "ok": False, "error": "empty after clean"})
            continue

        c["d_implied"] = c["impliedApy"].diff()
        c["roll_vol"] = c["d_implied"].rolling(roll_window, min_periods=max(5, roll_window // 2)).std()
        med_vol = float(c["roll_vol"].median()) if c["roll_vol"].notna().any() else 0.0005
        vol_floor = max(med_vol, 0.0005)
        c["roll_vol_f"] = c["roll_vol"].clip(lower=vol_floor)
        c["risk_adjusted"] = c["gap"] / c["roll_vol_f"]
        c["pt_mark"] = [
            _pt_mark(i, d) for i, d in zip(c["impliedApy"], c["days_to_expiry"])
        ]

        scored = c.dropna(subset=["risk_adjusted", "pt_mark"])
        if scored.empty:
            rows.append(
                {
                    "market_key": key,
                    "expiry": str(c["expiry"].iloc[0]),
                    "ok": False,
                    "error": "no scored days",
                }
            )
            continue

        best_i = scored["risk_adjusted"].idxmax()
        entry = scored.loc[best_i]
        # path from entry index in full cleaned frame
        idx = int(best_i)
        future = c.iloc[idx:].copy()
        future = future[future["days_to_expiry"] >= 7]
        entry_mark = float(entry["pt_mark"])
        if not future.empty and entry_mark > 0:
            dd_path = future["pt_mark"] / entry_mark - 1.0
            mdd = float(dd_path.min())
            mdd_date = str(future.loc[dd_path.idxmin(), "timestamp"]) if dd_path.notna().any() else None
            # terminal mark near end of path (proxy for approaching maturity)
            last = future.iloc[-1]
            terminal_mark = float(last["pt_mark"])
            realized_mtm_roc = terminal_mark / entry_mark - 1.0
        else:
            mdd, mdd_date = None, None
            realized_mtm_roc = None
            terminal_mark = None

        dte = float(entry["days_to_expiry"])
        # HTM economics at entry mark
        roc_htm = (1.0 / entry_mark - 1.0) if entry_mark > 0 else None
        apr_locked = float(entry["impliedApy"])  # consistent with P=(1+i)^(-d/365)

        rows.append(
            {
                "expiry": str(entry["expiry"]),
                "status": entry["status"] if "status" in entry.index else c["status"].iloc[0],
                "ok": True,
                "entry_date": str(entry["timestamp"])[:10],
                "entry_dte": dte,
                "entry_implied_apy": apr_locked,
                "entry_underlying_apy": float(entry["underlyingApy"])
                if "underlyingApy" in entry.index and pd.notna(entry["underlyingApy"])
                else None,
                "entry_gap": float(entry["gap"]),
                "risk_adjusted_score": float(entry["risk_adjusted"]),
                "entry_pt_mark": entry_mark,
                "max_drawdown": mdd,
                "max_drawdown_date": mdd_date[:10] if mdd_date else None,
                "roc_htm": roc_htm,
                "apr_locked": apr_locked,
                "terminal_pt_mark": terminal_mark,
                "roc_mtm_to_last": realized_mtm_roc,
                "address": str(c["market"].iloc[0]) if "market" in c.columns else None,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        cache_write_csv("best_entry_mdd_roc", out)
    return out
