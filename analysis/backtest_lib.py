"""Backtest helpers for notebook 06.

Q1 — Do incentive / points programmes coincide with richer PT fixed yields?
Q2 — How did prior Arbitrum PT-sUSDai markets behave (HTM / entry timing)?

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
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(
            highlight_df["timestamp"],
            highlight_df["impliedApy"] * 100,
            label="Implied APY (PT fixed rate)",
            color="#1f4e79",
            lw=2,
        )
        if "underlyingApy" in highlight_df.columns:
            ax.plot(
                highlight_df["timestamp"],
                highlight_df["underlyingApy"] * 100,
                label="Underlying APY (sUSDai)",
                color="#6b8f71",
                lw=1.5,
            )
        if "gap" in highlight_df.columns:
            ax.fill_between(
                highlight_df["timestamp"],
                highlight_df["underlyingApy"] * 100,
                highlight_df["impliedApy"] * 100,
                alpha=0.15,
                color="#1f4e79",
                label="Gap",
            )
        ax.set_title(f"PT-sUSDai {highlight_expiry} — fixed APR vs underlying over time")
        ax.set_ylabel("%")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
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
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.6 * nrows), sharey=False)
        axes_flat = list(axes.flatten()) if n > 1 else [axes]
        for ax in axes_flat[n:]:
            ax.set_visible(False)
        for ax, (expiry, c) in zip(axes_flat, valid):
            ax.plot(c["timestamp"], c["impliedApy"] * 100, color="#1f4e79", lw=1.6, label="Implied")
            if "underlyingApy" in c.columns:
                ax.plot(c["timestamp"], c["underlyingApy"] * 100, color="#6b8f71", lw=1.2, label="Underlying")
            status = c["status"].iloc[0] if "status" in c.columns else ""
            ax.set_title(f"sUSDai PT exp {expiry} ({status})")
            ax.set_ylabel("%")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", fontsize=8)
        fig.suptitle("PT-sUSDai — implied vs underlying APR by maturity", y=1.01, fontsize=13)
        fig.autofmt_xdate()
        fig.tight_layout()
        p = out_dir / "apr_history_all_susdai.png"
        fig.savefig(p, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths["all"] = p

    # --- Overlay implied APY vs days-to-expiry (performance / timing view) ---
    if valid:
        fig, ax = plt.subplots(figsize=(10, 5))
        for expiry, c in valid:
            if "days_to_expiry" not in c.columns:
                continue
            ax.plot(
                c["days_to_expiry"],
                c["impliedApy"] * 100,
                lw=1.4,
                label=expiry,
                alpha=0.85,
            )
        ax.invert_xaxis()  # time to maturity decreases toward expiry
        ax.set_xlabel("Days to expiry")
        ax.set_ylabel("Implied APY %")
        ax.set_title("PT-sUSDai implied APR vs days-to-expiry (all maturities)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8, title="Expiry")
        fig.tight_layout()
        p = out_dir / "apr_vs_dte_all_susdai.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["vs_dte"] = p

    return paths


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
