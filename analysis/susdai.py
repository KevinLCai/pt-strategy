"""Live data + calculations for the unlevered PT-sUSDai (25 Feb 2027, Arbitrum) trade memo.

Every remote pull is cached under data/susdai/ with a UTC timestamp.
If a pull fails, callers get an explicit error object — never a silent fill-in.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Constants / addresses (Arbitrum)
# ---------------------------------------------------------------------------

CHAIN_ID = 42161
MARKET = "0xf86119a39f8654f38acbbd5488bd83f3f51983c8"
PT = "0xe9d07c2a3588b9a25edd55664be44ecfe5f92fce"
YT = "0x9adc5ff64705ccedf6ba61cdac124a720c0ff902"
SY = "0x30ccf4bbee313fcd19f3e295b3ba2920a24e2f62"
SUSDAI = "0x0b2b2b2076d95dda7817e785989fe353fe955ef9"
USDAI = "0x0a1a1a107e45b7ced86833863f482bc5f4ed82ef"
USDC = "0xaf88d065e77c8cC2239327C5EDb3A432268e5831"
WETH = "0x82aF49447D8a07e3bd95BD0d56f35241523fBab1"
# Pendle Router V4 — same address on Arbitrum as other major chains (Hosted SDK convert `tx.to`)
PENDLE_ROUTER = "0x888888888889758F76e7103c6CbF23ABbF58F946"
PENDLE_ROUTER_STATIC = "0x263833d47eA3fA4a30d59B2E6C1A0e682eF1C078"
PENDLE_MARKET_FACTORY_V3 = "0x2FCb47B58350cD377f94d3821e7373Df60bD9Ced"
# Arbitrum Nitro precompile used for L1 calldata gas component
ARB_NODE_INTERFACE = "0x00000000000000000000000000000000000000C8"
# Circle USDC (FiatToken) storage: balances[account] @ slot 9, allowances[owner][spender] @ slot 10
USDC_BALANCE_SLOT = 9
USDC_ALLOWANCE_SLOT = 10

# Named dependency map for risk / diligence (Arbitrum).
# `role`: why this trade touches or relies on the contract.
CONTRACT_REGISTRY: list[dict[str, str]] = [
    {
        "layer": "Cash in / out",
        "name": "USDC (native Circle)",
        "symbol": "USDC",
        "address": USDC,
        "role": "Starting capital and final cash after exit; approve to Pendle Router on entry",
    },
    {
        "layer": "Execution",
        "name": "Pendle Router V4",
        "symbol": "Router",
        "address": PENDLE_ROUTER,
        "role": "User entrypoint — swapExactTokenForPt / redeem; Hosted SDK routes txs here",
    },
    {
        "layer": "Execution",
        "name": "Pendle RouterStatic",
        "symbol": "RouterStatic",
        "address": PENDLE_ROUTER_STATIC,
        "role": "Off-chain quotes only — no funds; not in the live tx path",
    },
    {
        "layer": "Pendle market",
        "name": "Pendle Market (LP pool)",
        "symbol": "PLP-sUSDai-25FEB2027",
        "address": MARKET,
        "role": "AMM that prices PT; holds SY/PT reserves; entry & early-exit liquidity",
    },
    {
        "layer": "Pendle market",
        "name": "Principal Token",
        "symbol": "PT-sUSDai-25FEB2027",
        "address": PT,
        "role": "What we buy and hold to maturity; redeems to underlying accounting unit via SY",
    },
    {
        "layer": "Pendle market",
        "name": "Yield Token",
        "symbol": "YT-sUSDai-25FEB2027",
        "address": YT,
        "role": "We do not hold YT; market/PT pricing still depends on the PT–YT–SY system",
    },
    {
        "layer": "Pendle market",
        "name": "Standardized Yield",
        "symbol": "SY-sUSDai",
        "address": SY,
        "role": "Pendle wrapper around sUSDai; market inventory; mint/redeem bridge PT↔sUSDai",
    },
    {
        "layer": "Pendle infra",
        "name": "Pendle Market Factory V3",
        "symbol": "MarketFactoryV3",
        "address": PENDLE_MARKET_FACTORY_V3,
        "role": "Deployed the market; upgrade/factory risk is protocol-level, not day-to-day tx",
    },
    {
        "layer": "Underlying (USD.AI)",
        "name": "Staked USDai vault",
        "symbol": "sUSDai",
        "address": SUSDAI,
        "role": "Yield-bearing share; NAV / credit risk lives here; SY.yieldToken; maturity exit asset",
    },
    {
        "layer": "Underlying (USD.AI)",
        "name": "USDai",
        "symbol": "USDai",
        "address": USDAI,
        "role": "Vault asset (sUSDai.asset); backing / mint-redeem of the dollar token",
    },
    {
        "layer": "Exit (optional)",
        "name": "DEX aggregators (e.g. Kyber / Odos routers)",
        "symbol": "Aggregator",
        "address": "per-quote (not fixed)",
        "role": "sUSDai→USDC at expiry or if Pendle convert uses enableAggregator on entry",
    },
]


def contract_registry_frame() -> pd.DataFrame:
    return pd.DataFrame(CONTRACT_REGISTRY)[
        ["layer", "name", "symbol", "address", "role"]
    ]

EXPIRY_UTC = datetime(2027, 2, 25, tzinfo=timezone.utc)
BOOK_NAV_USD = 1_000_000.0
ISSUER_CAP = 0.25
BASE_SIZE_USD = BOOK_NAV_USD * ISSUER_CAP  # $250k
QUOTE_SIZES_USD = (100_000, 250_000, 500_000)
# Pendle app default slippage tolerance for Buy PT (0.02%). Drives contract minPtOut.
ENTRY_SLIPPAGE = 0.0002

PENDLE_BASE = "https://api-v2.pendle.finance/core"
QUOTE_RECEIVER = "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045"
ARB_RPCS = (
    "https://arb1.arbitrum.io/rpc",
    "https://arbitrum-one-rpc.publicnode.com",
    "https://1rpc.io/arb",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "susdai"

USER_AGENT = "pt-strategy/0.1 (+susdai-memo)"


@dataclass
class PullResult:
    ok: bool
    source: str
    fetched_at: str
    data: Any = None
    error: str | None = None
    cache_path: str | None = None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def days_to_maturity(now: datetime | None = None) -> float:
    now = now or utc_now()
    return (EXPIRY_UTC - now).total_seconds() / 86400.0


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _ensure_cache_dir() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def cache_write(name: str, payload: Any, *, meta: dict[str, Any] | None = None) -> Path:
    _ensure_cache_dir()
    ts = utc_now().strftime("%Y%m%dT%H%M%SZ")
    path = CACHE_DIR / f"{name}_{ts}.json"
    envelope = {
        "name": name,
        "fetched_at_utc": utc_now_iso(),
        "meta": meta or {},
        "data": payload,
    }
    path.write_text(json.dumps(envelope, indent=2, default=str))
    latest = CACHE_DIR / f"{name}_latest.json"
    latest.write_text(path.read_text())
    return path


def cache_write_csv(name: str, df: pd.DataFrame) -> Path:
    _ensure_cache_dir()
    ts = utc_now().strftime("%Y%m%dT%H%M%SZ")
    path = CACHE_DIR / f"{name}_{ts}.csv"
    df.to_csv(path, index=False)
    latest = CACHE_DIR / f"{name}_latest.csv"
    df.to_csv(latest, index=False)
    return path


def _session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return sess


def _request(
    sess: requests.Session,
    method: str,
    url: str,
    *,
    retries: int = 3,
    timeout: float = 60,
    **kwargs: Any,
) -> requests.Response:
    last_exc: Exception | None = None
    for i in range(retries):
        try:
            resp = sess.request(method, url, timeout=timeout, **kwargs)
            if resp.status_code == 429:
                time.sleep(1.5 * (i + 1))
                continue
            return resp
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.0 * (i + 1))
    if last_exc:
        raise last_exc
    raise RuntimeError("request failed")


# ---------------------------------------------------------------------------
# Pendle market snapshot + history
# ---------------------------------------------------------------------------

def fetch_market_snapshot(sess: requests.Session | None = None) -> PullResult:
    """GET /v2/markets/all?isActive=true and filter to our market."""
    sess = sess or _session()
    source = f"{PENDLE_BASE}/v2/markets/all?isActive=true"
    try:
        markets: list[dict[str, Any]] = []
        skip = 0
        total = None
        while True:
            resp = _request(
                sess,
                "GET",
                f"{PENDLE_BASE}/v2/markets/all",
                params={"limit": 100, "skip": skip, "isActive": "true"},
            )
            resp.raise_for_status()
            payload = resp.json()
            page = payload.get("results") or []
            total = int(payload.get("total", total or len(page)))
            markets.extend(page)
            if not page or len(markets) >= total:
                break
            skip += 100

        market = next(
            (
                m
                for m in markets
                if str(m.get("address", "")).lower() == MARKET.lower()
                and int(m.get("chainId", 0)) == CHAIN_ID
            ),
            None,
        )
        if market is None:
            raise RuntimeError("sUSDai market not found in active Pendle universe")

        # Per-market data endpoint (still live; docs mark v2/.../data deprecated —
        # prefer markets/all for primary fields, keep this as a second snapshot).
        market_data: dict[str, Any] | None = None
        market_data_error: str | None = None
        try:
            md = _request(
                sess,
                "GET",
                f"{PENDLE_BASE}/v2/{CHAIN_ID}/markets/{MARKET}/data",
            )
            if md.ok:
                market_data = md.json()
            else:
                market_data_error = f"{md.status_code}: {md.text[:200]}"
        except Exception as exc:  # noqa: BLE001
            market_data_error = str(exc)

        # Swapping prices (PT vs underlying)
        sp = _request(
            sess,
            "GET",
            f"{PENDLE_BASE}/v1/sdk/{CHAIN_ID}/markets/{MARKET}/swapping-prices",
        )
        sp.raise_for_status()
        swapping = sp.json()

        # USD prices
        ids = f"{CHAIN_ID}-{PT},{CHAIN_ID}-{SUSDAI}"
        pr = _request(sess, "GET", f"{PENDLE_BASE}/v1/prices/assets", params={"ids": ids})
        prices = pr.json().get("prices", {}) if pr.ok else {}

        details = market.get("details") or {}
        out = {
            "market": market,
            "market_data_endpoint": market_data,
            "market_data_endpoint_error": market_data_error,
            "swapping_prices": swapping,
            "prices_usd": prices,
            "implied_apy": details.get("impliedApy"),
            "underlying_apy_spot": details.get("underlyingApy"),
            "liquidity_usd": details.get("liquidity"),
            "total_tvl_usd": details.get("totalTvl"),
            "total_sy": details.get("totalSy"),
            "total_pt": details.get("totalPt"),
            "yield_range": details.get("yieldRange"),
            "expiry": market.get("expiry"),
            "points": market.get("points") or [],
            "pt_to_underlying": swapping.get("ptToUnderlyingTokenRate"),
            "underlying_to_pt": swapping.get("underlyingTokenToPtRate"),
            "pt_usd": prices.get(f"{CHAIN_ID}-{PT.lower()}")
            or prices.get(f"{CHAIN_ID}-{PT}"),
            "susdai_usd": prices.get(f"{CHAIN_ID}-{SUSDAI.lower()}")
            or prices.get(f"{CHAIN_ID}-{SUSDAI}"),
            "days_to_maturity": days_to_maturity(),
        }
        path = cache_write("pendle_market_snapshot", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def fetch_market_history(sess: requests.Session | None = None) -> PullResult:
    """Daily implied/underlying APY + TVL; PT OHLCV for price history."""
    sess = sess or _session()
    source = f"{PENDLE_BASE}/v3/{CHAIN_ID}/markets/{MARKET}/historical-data"
    try:
        resp = _request(
            sess,
            "GET",
            f"{PENDLE_BASE}/v3/{CHAIN_ID}/markets/{MARKET}/historical-data",
            params={"time_frame": "day", "includeApyBreakdown": "true"},
        )
        resp.raise_for_status()
        hist = resp.json()

        ohlcv_resp = _request(
            sess,
            "GET",
            f"{PENDLE_BASE}/v4/{CHAIN_ID}/prices/{PT}/ohlcv",
            params={"time_frame": "day"},
        )
        ohlcv_raw = ohlcv_resp.json() if ohlcv_resp.ok else {"error": ohlcv_resp.text[:300]}

        # Parse OHLCV CSV-in-JSON if present
        pt_rows: list[dict[str, Any]] = []
        if isinstance(ohlcv_raw, dict) and isinstance(ohlcv_raw.get("results"), str):
            lines = ohlcv_raw["results"].strip().splitlines()
            if lines:
                header = lines[0].split(",")
                for line in lines[1:]:
                    parts = line.split(",")
                    row = dict(zip(header, parts))
                    try:
                        ts = int(float(row.get("time") or row.get("timestamp") or 0))
                        pt_rows.append(
                            {
                                "timestamp": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                                "pt_close": float(row.get("close") or "nan"),
                                "pt_volume": float(row["volume"]) if row.get("volume") not in (None, "") else None,
                            }
                        )
                    except Exception:  # noqa: BLE001
                        continue

        out = {"apy_tvl_history": hist, "pt_ohlcv": ohlcv_raw, "pt_price_rows": pt_rows}
        path = cache_write("pendle_market_history", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def history_frame(history_pull: PullResult) -> pd.DataFrame:
    if not history_pull.ok or not history_pull.data:
        return pd.DataFrame()
    rows = (history_pull.data.get("apy_tvl_history") or {}).get("results") or []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp")
    df["gap"] = df["impliedApy"] - df["underlyingApy"]
    pt_rows = history_pull.data.get("pt_price_rows") or []
    if pt_rows:
        pt = pd.DataFrame(pt_rows)
        pt["timestamp"] = pd.to_datetime(pt["timestamp"], utc=True)
        df = df.merge(pt[["timestamp", "pt_close"]], on="timestamp", how="left")
    return df


def underlying_avg_apy(hist_df: pd.DataFrame, window_days: int = 30) -> float | None:
    if hist_df.empty or "underlyingApy" not in hist_df.columns:
        return None
    tail = hist_df.dropna(subset=["underlyingApy"]).tail(window_days)
    if tail.empty:
        return None
    return float(tail["underlyingApy"].mean())


# ---------------------------------------------------------------------------
# Pendle convert quotes (entry / early exit)
# ---------------------------------------------------------------------------

def pendle_convert(
    token_in: str,
    amount_wei: int,
    token_out: str,
    *,
    slippage: float = 0.005,
    enable_aggregator: bool = True,
    sess: requests.Session | None = None,
) -> dict[str, Any]:
    sess = sess or _session()
    resp = _request(
        sess,
        "POST",
        f"{PENDLE_BASE}/v3/sdk/{CHAIN_ID}/convert",
        json={
            "inputs": [{"token": token_in, "amount": str(amount_wei)}],
            "outputs": [token_out],
            "receiver": QUOTE_RECEIVER,
            "slippage": slippage,
            "enableAggregator": enable_aggregator,
            "additionalData": "impliedApy,effectiveApy",
        },
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"convert {resp.status_code}: {resp.text[:400]}")
    payload = resp.json()
    routes = payload.get("routes") or []
    if not routes:
        raise RuntimeError("convert returned no routes")
    return routes[0]


def _pt_effective_from_usdc(usdc_in: float, pt_out: float) -> float | None:
    if pt_out <= 0 or usdc_in <= 0:
        return None
    return usdc_in / pt_out


def fixed_apy_from_pt_price(pt_effective: float, days: float) -> float | None:
    """fixed APY = (1/PT_effective)^(365/days) - 1"""
    if pt_effective is None or pt_effective <= 0 or days <= 0:
        return None
    return (1.0 / pt_effective) ** (365.0 / days) - 1.0


def _min_pt_out_from_route(route: dict[str, Any]) -> float | None:
    """Guaranteed PT out from convert `contractParamInfo.contractCallParams` (minPtOut)."""
    cpi = route.get("contractParamInfo") or {}
    names = cpi.get("contractCallParamsName") or []
    params = cpi.get("contractCallParams") or []
    if "minPtOut" not in names:
        return None
    raw = params[names.index("minPtOut")]
    try:
        return int(raw) / 1e18
    except (TypeError, ValueError):
        return None


def fetch_entry_quotes(
    sizes_usd: tuple[int, ...] | list[int] = QUOTE_SIZES_USD,
    sess: requests.Session | None = None,
    *,
    slippage: float = ENTRY_SLIPPAGE,
) -> PullResult:
    sess = sess or _session()
    source = f"{PENDLE_BASE}/v3/sdk/{CHAIN_ID}/convert USDC->PT"
    days = days_to_maturity()
    rows: list[dict[str, Any]] = []
    try:
        for size in sizes_usd:
            amount_wei = int(size * 1_000_000)  # USDC 6dp
            try:
                route = pendle_convert(USDC, amount_wei, PT, sess=sess, slippage=slippage)
                data = route.get("data") or {}
                out = (route.get("outputs") or [{}])[0]
                pt_out_expected = int(out.get("amount") or 0) / 1e18
                pt_out_min = _min_pt_out_from_route(route)
                # Memo Net APR uses min receive (slippage-bounded), matching the UI min PT.
                pt_out = pt_out_min if pt_out_min is not None else pt_out_expected
                usdc_in = float(size)
                pt_eff = _pt_effective_from_usdc(usdc_in, pt_out)
                pt_eff_expected = _pt_effective_from_usdc(usdc_in, pt_out_expected)
                impact = float(data.get("priceImpact") or 0)
                rows.append(
                    {
                        "size_usd": size,
                        "ok": True,
                        "error": None,
                        "pt_out": pt_out,
                        "pt_out_expected": pt_out_expected,
                        "pt_out_min": pt_out_min,
                        "slippage": slippage,
                        "usdc_in": usdc_in,
                        "pt_effective": pt_eff,
                        "fixed_apy_formula": fixed_apy_from_pt_price(pt_eff, days),
                        "fixed_apy_expected": fixed_apy_from_pt_price(pt_eff_expected, days)
                        if pt_eff_expected is not None
                        else None,
                        "effective_apy_sdk": data.get("effectiveApy"),
                        "price_impact": impact,
                        "price_impact_bp": impact * 10_000,
                        "fee_usd": (data.get("fee") or {}).get("usd"),
                        "implied_apy_before": (data.get("impliedApy") or {}).get("before"),
                        "implied_apy_after": (data.get("impliedApy") or {}).get("after"),
                        "aggregator": data.get("aggregatorType"),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "size_usd": size,
                        "ok": False,
                        "error": str(exc)[:300],
                        "pt_out": None,
                        "pt_out_expected": None,
                        "pt_out_min": None,
                        "slippage": slippage,
                        "usdc_in": float(size),
                        "pt_effective": None,
                        "fixed_apy_formula": None,
                        "fixed_apy_expected": None,
                        "effective_apy_sdk": None,
                        "price_impact": None,
                        "price_impact_bp": None,
                        "fee_usd": None,
                        "implied_apy_before": None,
                        "implied_apy_after": None,
                        "aggregator": None,
                    }
                )
            time.sleep(0.4)
        path = cache_write(
            "pendle_entry_quotes",
            rows,
            meta={"source": source, "days": days, "slippage": slippage},
        )
        return PullResult(True, source, utc_now_iso(), rows, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def fetch_early_exit_quotes(
    sizes_usd: tuple[int, ...] | list[int] = QUOTE_SIZES_USD,
    pt_usd: float | None = None,
    sess: requests.Session | None = None,
) -> PullResult:
    sess = sess or _session()
    source = f"{PENDLE_BASE}/v3/sdk/{CHAIN_ID}/convert PT->USDC"
    if pt_usd is None or pt_usd <= 0:
        return PullResult(False, source, utc_now_iso(), error="pt_usd required for sizing PT in")
    rows: list[dict[str, Any]] = []
    try:
        for size in sizes_usd:
            pt_wei = int((size / pt_usd) * 1e18)
            try:
                route = pendle_convert(PT, pt_wei, USDC, sess=sess, slippage=0.01)
                data = route.get("data") or {}
                out = (route.get("outputs") or [{}])[0]
                usdc_out = int(out.get("amount") or 0) / 1e6
                impact = float(data.get("priceImpact") or 0)
                rows.append(
                    {
                        "size_usd": size,
                        "ok": True,
                        "error": None,
                        "pt_in": pt_wei / 1e18,
                        "usdc_out": usdc_out,
                        "price_impact": impact,
                        "price_impact_bp": impact * 10_000,
                        "fee_usd": (data.get("fee") or {}).get("usd"),
                        "aggregator": data.get("aggregatorType"),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "size_usd": size,
                        "ok": False,
                        "error": str(exc)[:300],
                        "pt_in": pt_wei / 1e18,
                        "usdc_out": None,
                        "price_impact": None,
                        "price_impact_bp": None,
                        "fee_usd": None,
                        "aggregator": None,
                    }
                )
            time.sleep(0.4)
        path = cache_write("pendle_early_exit_quotes", rows, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), rows, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def fetch_limit_order_book(
    *,
    precision_decimal: int = 1,
    sess: requests.Session | None = None,
) -> PullResult:
    """Pendle limit-order book for this market (not the AMM curve).

    GET /v2/limit-orders/book/{chainId}?market=…&precisionDecimal=…
    - longYieldEntries: makers long yield (buy YT / sell PT) — supply of PT to takers
    - shortYieldEntries: makers short yield (sell YT / buy PT) — demand for PT
    """
    sess = sess or _session()
    source = f"{PENDLE_BASE}/v2/limit-orders/book/{CHAIN_ID}"
    try:
        resp = _request(
            sess,
            "GET",
            source,
            params={"market": MARKET, "precisionDecimal": int(precision_decimal)},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"order book {resp.status_code}: {resp.text[:300]}")
        payload = resp.json()

        def _side(entries: list[dict[str, Any]] | None, side: str) -> list[dict[str, Any]]:
            rows = []
            for e in entries or []:
                size_wei = int(e.get("limitOrderSize") or 0)
                rows.append(
                    {
                        "side": side,
                        "implied_apy": float(e.get("impliedApy") or 0),
                        "size_py": size_wei / 1e18,
                        "incentive_qualified_py": int(e.get("incentiveQualifiedPySize") or 0) / 1e18,
                    }
                )
            return rows

        long_rows = _side(payload.get("longYieldEntries"), "long_yield (sell PT / buy YT)")
        short_rows = _side(payload.get("shortYieldEntries"), "short_yield (buy PT / sell YT)")
        out = {
            "precision_decimal": precision_decimal,
            "long_yield": long_rows,
            "short_yield": short_rows,
            "long_yield_total_py": sum(r["size_py"] for r in long_rows),
            "short_yield_total_py": sum(r["size_py"] for r in short_rows),
            "raw": payload,
        }
        path = cache_write("pendle_order_book", out, meta={"source": source, "market": MARKET})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def fetch_exit_slippage_ladder(
    sizes_usd: tuple[float, ...] | list[float] | None = None,
    *,
    pt_usd: float | None = None,
    sess: requests.Session | None = None,
) -> PullResult:
    """PT → USDC market-exit quotes across sizes (AMM + aggregator via convert)."""
    sess = sess or _session()
    source = f"{PENDLE_BASE}/v3/sdk/{CHAIN_ID}/convert PT->USDC ladder"
    sizes = list(sizes_usd or (25_000, 50_000, 100_000, 250_000, 350_000, 450_000, 500_000, 750_000, 1_000_000))
    if pt_usd is None or pt_usd <= 0:
        snap = fetch_market_snapshot(sess)
        if snap.ok and snap.data:
            pt_usd = snap.data.get("pt_usd") or snap.data.get("pt_to_underlying")
        if pt_usd is None or pt_usd <= 0:
            return PullResult(False, source, utc_now_iso(), error="pt_usd unavailable for exit ladder")
    rows: list[dict[str, Any]] = []
    try:
        for size in sizes:
            pt_wei = int((float(size) / float(pt_usd)) * 1e18)
            try:
                route = pendle_convert(PT, pt_wei, USDC, sess=sess, slippage=0.05)
                data = route.get("data") or {}
                out = (route.get("outputs") or [{}])[0]
                usdc_out = int(out.get("amount") or 0) / 1e6
                impact = float(data.get("priceImpact") or 0)
                recovery = (usdc_out / float(size)) if size else None
                drawdown = (1.0 - recovery) if recovery is not None else None
                rows.append(
                    {
                        "size_usd": float(size),
                        "ok": True,
                        "error": None,
                        "pt_in": pt_wei / 1e18,
                        "usdc_out": usdc_out,
                        "price_impact": impact,
                        "price_impact_bp": impact * 10_000,
                        "recovery_vs_size": recovery,
                        "drawdown_vs_size": drawdown,
                        "aggregator": data.get("aggregatorType"),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "size_usd": float(size),
                        "ok": False,
                        "error": str(exc)[:300],
                        "pt_in": pt_wei / 1e18,
                        "usdc_out": None,
                        "price_impact": None,
                        "price_impact_bp": None,
                        "recovery_vs_size": None,
                        "drawdown_vs_size": None,
                        "aggregator": None,
                    }
                )
            time.sleep(0.35)
        path = cache_write(
            "pendle_exit_slippage_ladder",
            rows,
            meta={"source": source, "pt_usd": pt_usd},
        )
        return PullResult(True, source, utc_now_iso(), rows, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def find_max_size_under_exit_drawdown(
    *,
    max_drawdown: float = 0.05,
    low_usd: int = 25_000,
    high_usd: int = 2_000_000,
    pt_usd: float | None = None,
    sess: requests.Session | None = None,
) -> PullResult:
    """Largest PT→USDC size with (1 - USDC_out/size) ≤ max_drawdown (e.g. 5%).

    Uses binary search on convert quotes. Liquidity cliffs surface as convert failures.
    """
    sess = sess or _session()
    source = f"pendle convert binary search exit DD≤{max_drawdown:.0%}"
    if pt_usd is None or pt_usd <= 0:
        snap = fetch_market_snapshot(sess)
        if snap.ok and snap.data:
            pt_usd = snap.data.get("pt_usd") or snap.data.get("pt_to_underlying")
        if pt_usd is None or pt_usd <= 0:
            return PullResult(False, source, utc_now_iso(), error="pt_usd unavailable")
    best: dict[str, Any] | None = None
    tried: list[dict[str, Any]] = []
    lo, hi = int(low_usd), int(high_usd)
    try:
        for _ in range(14):
            mid = int((lo + hi) / 2)
            mid = max(mid, low_usd)
            pt_wei = int((mid / float(pt_usd)) * 1e18)
            try:
                route = pendle_convert(PT, pt_wei, USDC, sess=sess, slippage=max(0.05, max_drawdown + 0.01))
                data = route.get("data") or {}
                usdc_out = int((route.get("outputs") or [{}])[0].get("amount") or 0) / 1e6
                recovery = usdc_out / mid if mid else 0.0
                dd = 1.0 - recovery
                impact = float(data.get("priceImpact") or 0)
                row = {
                    "size_usd": mid,
                    "ok": True,
                    "usdc_out": usdc_out,
                    "drawdown": dd,
                    "price_impact_bp": impact * 10_000,
                    "error": None,
                }
                tried.append(row)
                if usdc_out > 0 and dd <= max_drawdown:
                    best = row
                    lo = mid + 1
                else:
                    hi = mid - 1
            except Exception as exc:  # noqa: BLE001
                tried.append({"size_usd": mid, "ok": False, "error": str(exc)[:200]})
                hi = mid - 1
            time.sleep(0.3)
            if hi < lo:
                break
        out = {
            "max_drawdown": max_drawdown,
            "best": best,
            "tried": tried,
            "pt_usd": pt_usd,
            "note": (
                "Drawdown = 1 − (USDC out / size), vs marking size at the PT USD used for sizing. "
                "Binding limit is often AMM liquidity (convert fails) before 5% impact."
            ),
        }
        path = cache_write("pendle_max_exit_under_dd", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def find_max_routable_entry(
    *,
    low_usd: int = 50_000,
    high_usd: int = 5_000_000,
    max_impact_bp: float = 100.0,
    sess: requests.Session | None = None,
) -> PullResult:
    """Binary-search largest USDC->PT size that routes with |impact| <= max_impact_bp."""
    sess = sess or _session()
    source = "pendle convert binary search max routable"
    days = days_to_maturity()
    best: dict[str, Any] | None = None
    tried: list[dict[str, Any]] = []
    lo, hi = low_usd, high_usd
    try:
        for _ in range(12):
            mid = int((lo + hi) / 2)
            mid = max(mid, low_usd)
            try:
                route = pendle_convert(USDC, int(mid * 1_000_000), PT, sess=sess)
                data = route.get("data") or {}
                out = (route.get("outputs") or [{}])[0]
                pt_out = int(out.get("amount") or 0) / 1e18
                impact = float(data.get("priceImpact") or 0)
                impact_bp = abs(impact) * 10_000
                pt_eff = _pt_effective_from_usdc(float(mid), pt_out)
                row = {
                    "size_usd": mid,
                    "ok": True,
                    "price_impact_bp": impact_bp,
                    "pt_out": pt_out,
                    "pt_effective": pt_eff,
                    "fixed_apy_formula": fixed_apy_from_pt_price(pt_eff, days),
                    "effective_apy_sdk": data.get("effectiveApy"),
                    "error": None,
                }
                tried.append(row)
                if impact_bp <= max_impact_bp and pt_out > 0:
                    best = row
                    lo = mid + 1
                else:
                    hi = mid - 1
            except Exception as exc:  # noqa: BLE001
                tried.append({"size_usd": mid, "ok": False, "error": str(exc)[:200]})
                hi = mid - 1
            time.sleep(0.35)
            if hi < lo:
                break
        out = {"best": best, "tried": tried, "max_impact_bp": max_impact_bp}
        path = cache_write("pendle_max_routable", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


# ---------------------------------------------------------------------------
# Maturity exit: sUSDai -> USDC via Kyber + Odos
# ---------------------------------------------------------------------------

def fetch_kyber_susdai_to_usdc(amount_susdai: float, sess: requests.Session | None = None) -> PullResult:
    sess = sess or _session()
    source = "https://aggregator-api.kyberswap.com/arbitrum/api/v1/routes"
    amount_wei = int(amount_susdai * 1e18)
    try:
        resp = _request(
            sess,
            "GET",
            source,
            params={"tokenIn": SUSDAI, "tokenOut": USDC, "amountIn": str(amount_wei)},
            headers={"X-Client-Id": "pt-strategy"},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"kyber {resp.status_code}: {resp.text[:300]}")
        payload = resp.json()
        summary = ((payload.get("data") or {}).get("routeSummary")) or {}
        usdc_out = int(summary.get("amountOut") or 0) / 1e6
        in_usd = float(summary.get("amountInUsd") or amount_susdai)
        out_usd = float(summary.get("amountOutUsd") or usdc_out)
        # cost vs NAV-ish: usdc per 1 sUSDai input unit valued at amountInUsd
        out = {
            "aggregator": "kyberswap",
            "amount_susdai": amount_susdai,
            "usdc_out": usdc_out,
            "amount_in_usd": in_usd,
            "amount_out_usd": out_usd,
            "slippage_vs_in_usd": (out_usd / in_usd - 1.0) if in_usd else None,
            "raw": payload,
        }
        path = cache_write(f"kyber_exit_{int(amount_susdai)}", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def fetch_odos_susdai_to_usdc(amount_susdai: float, sess: requests.Session | None = None) -> PullResult:
    sess = sess or _session()
    source = "https://api.odos.xyz/sor/quote/v2"
    amount_wei = str(int(amount_susdai * 1e18))
    try:
        resp = _request(
            sess,
            "POST",
            source,
            json={
                "chainId": CHAIN_ID,
                "inputTokens": [{"tokenAddress": SUSDAI, "amount": amount_wei}],
                "outputTokens": [{"tokenAddress": USDC, "proportion": 1}],
                "slippageLimitPercent": 1.0,
            },
        )
        if resp.status_code != 200:
            raise RuntimeError(f"odos {resp.status_code}: {resp.text[:300]}")
        payload = resp.json()
        out_amts = payload.get("outAmounts") or payload.get("out_amounts") or []
        usdc_out = int(out_amts[0]) / 1e6 if out_amts else None
        # Odos priceImpact is often in percent
        pi = payload.get("priceImpact")
        out = {
            "aggregator": "odos",
            "amount_susdai": amount_susdai,
            "usdc_out": usdc_out,
            "price_impact_pct": pi,
            "raw": {k: payload[k] for k in payload if k != "pathVizImage"},
        }
        path = cache_write(f"odos_exit_{int(amount_susdai)}", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def fetch_maturity_exit_quotes(
    sizes_usd: tuple[int, ...] | list[int] = QUOTE_SIZES_USD,
    susdai_usd: float | None = None,
    sess: requests.Session | None = None,
) -> PullResult:
    """sUSDai -> USDC at sizes. Amount of sUSDai ≈ size_usd / susdai_usd (NAV~price)."""
    sess = sess or _session()
    source = "kyber+odos maturity exits"
    if not susdai_usd or susdai_usd <= 0:
        return PullResult(
            False,
            source,
            utc_now_iso(),
            error="susdai_usd price required to size maturity exits",
        )
    rows: list[dict[str, Any]] = []
    try:
        for size in sizes_usd:
            amt = size / susdai_usd
            kyber = fetch_kyber_susdai_to_usdc(amt, sess=sess)
            odos = fetch_odos_susdai_to_usdc(amt, sess=sess)
            row: dict[str, Any] = {
                "size_usd": size,
                "susdai_in": amt,
                "kyber_ok": kyber.ok,
                "kyber_usdc_out": None if not kyber.ok else kyber.data.get("usdc_out"),
                "kyber_cost": None if not kyber.ok else kyber.data.get("slippage_vs_in_usd"),
                "kyber_error": kyber.error,
                "odos_ok": odos.ok,
                "odos_usdc_out": None if not odos.ok else odos.data.get("usdc_out"),
                "odos_price_impact_pct": None if not odos.ok else odos.data.get("price_impact_pct"),
                "odos_error": odos.error,
            }
            # Best USDC out among ok aggregators
            outs = [v for v in (row["kyber_usdc_out"], row["odos_usdc_out"]) if v is not None]
            row["best_usdc_out"] = max(outs) if outs else None
            row["best_cost_vs_size"] = (
                (row["best_usdc_out"] / size - 1.0) if row["best_usdc_out"] is not None else None
            )
            rows.append(row)
            time.sleep(0.3)
        path = cache_write("maturity_exit_quotes", rows, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), rows, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


# ---------------------------------------------------------------------------
# On-chain
# ---------------------------------------------------------------------------

def _eth_rpc(method: str, params: list[Any], *, timeout: int = 45) -> Any:
    last_err: Any = None
    for rpc in ARB_RPCS:
        try:
            resp = requests.post(
                rpc,
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
            payload = resp.json()
            if "error" in payload:
                last_err = payload["error"]
                continue
            return payload.get("result")
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
    raise RuntimeError(last_err or f"{method} failed")


def _eth_call(to: str, data: str) -> str:
    result = _eth_rpc("eth_call", [{"to": to, "data": data}, "latest"])
    if result and result != "0x":
        return result
    raise RuntimeError(f"empty eth_call result for {to}")


def _dec(result: str) -> int:
    return int(result, 16)


def _mapping_slot(key_addr: str, slot: int) -> str:
    from web3 import Web3

    raw = bytes.fromhex(key_addr[2:].lower().zfill(64) + format(int(slot), "064x"))
    return "0x" + Web3.keccak(raw).hex().removeprefix("0x")


def _mapping_slot2(key_a: str, key_b: str, slot: int) -> str:
    from web3 import Web3

    inner = _mapping_slot(key_a, slot)
    raw = bytes.fromhex(key_b[2:].lower().zfill(64) + inner[2:])
    return "0x" + Web3.keccak(raw).hex().removeprefix("0x")


def fetch_eth_usd(sess: requests.Session | None = None) -> PullResult:
    """ETH/USD for gas costing — Pendle WETH price first, CoinGecko fallback."""
    sess = sess or _session()
    source = f"{PENDLE_BASE}/v1/prices/assets WETH"
    try:
        resp = _request(
            sess,
            "GET",
            f"{PENDLE_BASE}/v1/prices/assets",
            params={"ids": f"{CHAIN_ID}-{WETH}"},
        )
        if resp.status_code == 200:
            prices = (resp.json() or {}).get("prices") or {}
            px = prices.get(f"{CHAIN_ID}-{WETH.lower()}") or prices.get(f"{CHAIN_ID}-{WETH}")
            if px is None:
                # API may normalize address casing in keys
                for k, v in prices.items():
                    if k.lower().endswith(WETH.lower()):
                        px = v
                        break
            if px is not None:
                out = {"eth_usd": float(px), "source": "pendle_weth"}
                path = cache_write("eth_usd", out, meta={"source": source})
                return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
        # fallback
        source = "coingecko ethereum/usd"
        cg = sess.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": "ethereum", "vs_currencies": "usd"},
            timeout=30,
        )
        cg.raise_for_status()
        eth_usd = float(cg.json()["ethereum"]["usd"])
        out = {"eth_usd": eth_usd, "source": "coingecko"}
        path = cache_write("eth_usd", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def estimate_entry_gas(
    size_usd: float = BASE_SIZE_USD,
    *,
    include_approve: bool = True,
    sess: requests.Session | None = None,
) -> PullResult:
    """Gas USD for the live USDC→PT entry call (Pendle ``swapExactTokenForPt``).

    Uses Hosted SDK convert ``tx`` calldata, then:
      1. ``eth_estimateGas`` with USDC balance/allowance state overrides
      2. Arbitrum ``NodeInterface.gasEstimateL1Component`` for L1 calldata gas
      3. Live ``eth_gasPrice`` × ETH/USD

    Falls back to SDK ``data.gasUsed`` if on-chain estimate reverts.
    Optional one-time USDC ``approve(Router, max)`` is estimated separately and
    added when ``include_approve`` is True (first-trade path).
    """
    sess = sess or _session()
    source = f"entry gas USDC→PT ${size_usd:,.0f}"
    try:
        amount_wei = int(float(size_usd) * 1_000_000)
        route = pendle_convert(USDC, amount_wei, PT, sess=sess)
        tx = route.get("tx") or {}
        data = route.get("data") or {}
        method = ((route.get("contractParamInfo") or {}).get("method")) or "swapExactTokenForPt"
        sdk_gas = int(data.get("gasUsed") or 0) or None
        if not tx.get("to") or not tx.get("data"):
            raise RuntimeError("convert route missing tx.to / tx.data")

        from_addr = (tx.get("from") or QUOTE_RECEIVER).lower()
        to_addr = tx["to"]
        call_data = tx["data"]
        if not call_data.startswith("0x"):
            call_data = "0x" + call_data

        bal_slot = _mapping_slot(from_addr, USDC_BALANCE_SLOT)
        allow_slot = _mapping_slot2(from_addr, PENDLE_ROUTER.lower(), USDC_ALLOWANCE_SLOT)
        overrides = {
            USDC: {
                "stateDiff": {
                    bal_slot: "0x" + format(10**15, "064x"),  # 1e9 USDC
                    allow_slot: "0x" + ("f" * 64),
                }
            }
        }

        gas_l2 = None
        gas_source = None
        estimate_error = None
        try:
            est_hex = _eth_rpc(
                "eth_estimateGas",
                [
                    {
                        "from": from_addr,
                        "to": to_addr,
                        "data": call_data,
                        "value": "0x0",
                    },
                    "latest",
                    overrides,
                ],
            )
            gas_l2 = int(est_hex, 16)
            gas_source = "eth_estimateGas+stateDiff"
        except Exception as exc:  # noqa: BLE001
            estimate_error = str(exc)
            if sdk_gas is None:
                raise
            gas_l2 = sdk_gas
            gas_source = "pendle_sdk_gasUsed"

        gas_l1 = 0
        try:
            from eth_abi import encode
            from web3 import Web3

            selector = Web3.keccak(text="gasEstimateL1Component(address,bool,bytes)")[:4]
            encoded = encode(
                ["address", "bool", "bytes"],
                [Web3.to_checksum_address(to_addr), False, bytes.fromhex(call_data[2:])],
            )
            l1_data = "0x" + selector.hex().removeprefix("0x") + encoded.hex()
            l1_res = _eth_rpc("eth_call", [{"to": ARB_NODE_INTERFACE, "data": l1_data}, "latest"])
            gas_l1 = int(l1_res[2:66], 16)
        except Exception as exc:  # noqa: BLE001
            estimate_error = (estimate_error + "; " if estimate_error else "") + f"L1 component: {exc}"

        gas_swap = int(gas_l2) + int(gas_l1)
        gas_price_wei = int(_eth_rpc("eth_gasPrice", []), 16)

        approve_gas = None
        if include_approve:
            # approve(address,uint256) — first-trade path if allowance is zero
            approve_data = (
                "0x095ea7b3"
                + PENDLE_ROUTER[2:].lower().zfill(64)
                + ("f" * 64)
            )
            try:
                approve_gas = int(
                    _eth_rpc(
                        "eth_estimateGas",
                        [{"from": from_addr, "to": USDC, "data": approve_data, "value": "0x0"}, "latest"],
                    ),
                    16,
                )
            except Exception:
                approve_gas = 46_000  # typical ERC-20 approve

        gas_total = gas_swap + (int(approve_gas) if approve_gas is not None else 0)
        eth_px = fetch_eth_usd(sess=sess)
        if not eth_px.ok:
            raise RuntimeError(f"ETH/USD failed: {eth_px.error}")
        eth_usd = float(eth_px.data["eth_usd"])
        gas_eth = gas_total * gas_price_wei / 1e18
        gas_usd = gas_eth * eth_usd
        swap_usd = (gas_swap * gas_price_wei / 1e18) * eth_usd
        approve_usd = (
            None
            if approve_gas is None
            else (int(approve_gas) * gas_price_wei / 1e18) * eth_usd
        )

        out = {
            "size_usd": float(size_usd),
            "method": method,
            "tx_to": to_addr,
            "tx_from": from_addr,
            "aggregator": data.get("aggregatorType"),
            "gas_l2": int(gas_l2),
            "gas_l1_component": int(gas_l1),
            "gas_swap": gas_swap,
            "gas_approve": approve_gas,
            "gas_total": gas_total,
            "gas_source": gas_source,
            "sdk_gas_used": sdk_gas,
            "gas_price_wei": gas_price_wei,
            "gas_price_gwei": gas_price_wei / 1e9,
            "eth_usd": eth_usd,
            "eth_usd_source": eth_px.data.get("source"),
            "gas_eth": gas_eth,
            "gas_usd": gas_usd,
            "gas_usd_swap_only": swap_usd,
            "gas_usd_approve": approve_usd,
            "include_approve": include_approve,
            "estimate_error": estimate_error,
            "tx_data_bytes": (len(call_data) - 2) // 2,
        }
        path = cache_write("entry_gas_estimate", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


def fetch_onchain() -> PullResult:
    source = "arbitrum eth_call"
    try:
        susdai_supply = _dec(_eth_call(SUSDAI, "0x18160ddd")) / 1e18
        susdai_decimals = _dec(_eth_call(SUSDAI, "0x313ce567"))
        total_assets = _dec(_eth_call(SUSDAI, "0x01e1d114")) / 1e18  # ERC4626 totalAssets()
        # convertToAssets(1e18)
        cta = _eth_call(SUSDAI, "0x07a2d13a" + hex(10**18)[2:].zfill(64))
        nav_per_share = _dec(cta) / 1e18
        # SY balance of sUSDai
        sy_bal = _dec(_eth_call(SUSDAI, "0x70a08231" + SY[2:].lower().zfill(64))) / 1e18
        pt_supply = _dec(_eth_call(PT, "0x18160ddd")) / 1e18
        # idle USDai sitting in the vault contract
        idle_usdai = _dec(_eth_call(USDAI, "0x70a08231" + SUSDAI[2:].lower().zfill(64))) / 1e18
        # asset() on sUSDai
        asset_raw = _eth_call(SUSDAI, "0x38d52e0f")
        asset_addr = "0x" + asset_raw[-40:]

        # ERC-7540 view probes (requestId=0, controller=zero) — best-effort.
        erc7540: dict[str, Any] = {"readable": False, "notes": [], "views": {}}
        probes = {
            "pendingRedeemRequest": "0xf5a23d8d",
            "claimableRedeemRequest": "0xeaed1d07",
            "pendingDepositRequest": "0x26c6f96c",
            "claimableDepositRequest": "0x995ea21a",
        }
        for name, sel in probes.items():
            try:
                data = sel + ("0" * 64) + ("0" * 64)
                raw = _eth_call(SUSDAI, data)
                val = _dec(raw) / 1e18
                erc7540["views"][name] = val
                erc7540["notes"].append(f"{name}(0,0x0)={val}")
                erc7540["readable"] = True
            except Exception as exc:  # noqa: BLE001
                erc7540["notes"].append(f"{name}: not readable ({str(exc)[:80]})")

        # USD.AI uses 30-day windows — document operational queue even if 7540 unread
        erc7540["operational_queue"] = (
            "USD.AI / sUSDai unstake uses rolling 30-day windows. "
            "On-chain ERC-7540 redeem/deposit request views were probed with "
            "requestId=0 and zero controller (aggregate backlog may need issuer indexer)."
        )

        # Arbitrum totalSupply excludes shares bridged to other chains; totalShares is the full count.
        total_shares = _dec(_eth_call(SUSDAI, "0x3a98ef39")) / 1e18
        bridged_supply = _dec(_eth_call(SUSDAI, "0x11c301e0")) / 1e18
        loan_router_raw = _eth_call(SUSDAI, "0x66518b81")[2:]
        balances_raw = _eth_call(SUSDAI, "0x7bb98a68")[2:]
        queue_raw = _eth_call(SUSDAI, "0xf4a6564d")[2:]
        words = lambda h: [int(h[i : i + 64], 16) for i in range(0, len(h), 64)]
        vault = {
            "nav": _dec(_eth_call(SUSDAI, "0xc1590cd7")) / 1e18,
            "balances": [w / 1e18 for w in words(balances_raw)],
            "loan_router_balances": [w / 1e18 for w in words(loan_router_raw)],
            "deposit_timelock_balance": _dec(_eth_call(SUSDAI, "0x37d0a739")) / 1e18,
            "deposit_share_price": _dec(_eth_call(SUSDAI, "0x1eb510a1")) / 1e18,
            "redemption_share_price": _dec(_eth_call(SUSDAI, "0xecab31a0")) / 1e18,
            "redemption_queue_info": words(queue_raw),
            "redemption_timestamp": _dec(_eth_call(SUSDAI, "0x1b235437")),
        }
        usdai_supply = _dec(_eth_call(USDAI, "0x18160ddd")) / 1e18

        pendle_share = sy_bal / total_shares if total_shares else None
        out = {
            "susdai_total_supply": susdai_supply,
            "susdai_total_shares": total_shares,
            "susdai_bridged_supply": bridged_supply,
            "usdai_total_supply_arbitrum": usdai_supply,
            "vault": vault,
            "susdai_decimals": susdai_decimals,
            "total_assets_usdai": total_assets,
            "nav_per_share": nav_per_share,
            "sy_susdai_balance": sy_bal,
            "pendle_share_of_supply": pendle_share,
            "idle_usdai_in_vault": idle_usdai,
            "pt_total_supply": pt_supply,
            "asset_address": asset_addr,
            "erc7540": erc7540,
        }
        path = cache_write("onchain", out, meta={"source": source})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


# ---------------------------------------------------------------------------
# PT holders (concentration)
# ---------------------------------------------------------------------------

def _known_pt_holder_label(address: str) -> str:
    a = address.lower()
    known = {
        MARKET.lower(): "Pendle market (AMM inventory)",
        SY.lower(): "SY-sUSDai",
        YT.lower(): "YT-sUSDai",
        PENDLE_ROUTER.lower(): "Pendle Router V4",
        SUSDAI.lower(): "sUSDai vault",
        USDAI.lower(): "USDai",
    }
    return known.get(a, "")


def fetch_pt_top_holders(
    *,
    top_n: int = 25,
    verify_onchain: bool = True,
    sess: requests.Session | None = None,
) -> PullResult:
    """Largest PT-sUSDai holders for the live Feb-2027 market (Arbitrum).

    Primary source: Arbiscan token-holders table (needs ``totalSupply`` as ``s``).
    Optionally re-reads ``balanceOf`` on-chain for the listed addresses.
    """
    sess = sess or _session()
    source = f"arbiscan tokenholders + eth_call balanceOf ({PT})"
    try:
        supply_raw = _dec(_eth_call(PT, "0x18160ddd"))
        supply = supply_raw / 1e18
        if supply <= 0:
            return PullResult(False, source, utc_now_iso(), error="PT totalSupply is zero")

        url = (
            "https://arbiscan.io/token/generic-tokenholders2"
            f"?m=normal&a={PT}&s={supply_raw}&sid={PT}&p=1"
        )
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
            "Referer": f"https://arbiscan.io/token/{PT}",
        }
        # warm session / cookie
        sess.get(f"https://arbiscan.io/token/{PT}", timeout=60, headers=headers)
        resp = sess.get(url, timeout=60, headers=headers)
        if resp.status_code != 200:
            return PullResult(
                False, source, utc_now_iso(), error=f"Arbiscan holders HTTP {resp.status_code}"
            )

        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:  # pragma: no cover
            return PullResult(False, source, utc_now_iso(), error=f"bs4 required: {exc}")

        soup = BeautifulSoup(resp.text, "html.parser")
        rows_out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for table in soup.select("table"):
            body_rows = table.select("tbody tr")
            if len(body_rows) < 5:
                continue
            for tr in body_rows:
                href = None
                for a in tr.select("a"):
                    h = a.get("href") or ""
                    m = re.search(r"[?&]a=(0x[a-fA-F0-9]{40})", h, re.I)
                    if m:
                        href = m.group(1)
                        break
                if not href:
                    continue
                addr = href.lower()
                if addr in seen:
                    continue
                texts = [td.get_text(" ", strip=True) for td in tr.select("td")]
                # typical: rank | address | blank | quantity | share% | blank
                # Do not take the rank integer as quantity — prefer the largest
                # comma-formatted balance in the row.
                nums: list[float] = []
                share = None
                for t in texts:
                    if t.endswith("%"):
                        try:
                            share = float(t.rstrip("%").replace(",", ""))
                        except ValueError:
                            pass
                        continue
                    if re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+\.[0-9]+", t):
                        nums.append(float(t.replace(",", "")))
                    elif re.fullmatch(r"[0-9]{4,}", t):
                        nums.append(float(t))
                qty = max(nums) if nums else None
                if qty is None:
                    continue
                seen.add(addr)
                rows_out.append(
                    {
                        "rank": len(rows_out) + 1,
                        "address": addr,
                        "label": _known_pt_holder_label(addr),
                        "balance_pt": qty,
                        "share_pct_arbiscan": share,
                        "share_pct_of_supply": 100.0 * qty / supply if supply else None,
                    }
                )
                if len(rows_out) >= int(top_n):
                    break
            if len(rows_out) >= int(top_n):
                break

        if not rows_out:
            return PullResult(
                False,
                source,
                utc_now_iso(),
                error="Could not parse Arbiscan holders table (page layout/CF block?)",
            )

        if verify_onchain:
            for row in rows_out:
                try:
                    raw = _eth_call(PT, "0x70a08231" + row["address"][2:].zfill(64))
                    bal = _dec(raw) / 1e18
                    row["balance_pt_onchain"] = bal
                    row["share_pct_of_supply"] = 100.0 * bal / supply if supply else None
                except Exception as exc:  # noqa: BLE001
                    row["balance_pt_onchain"] = None
                    row["onchain_error"] = str(exc)
                time.sleep(0.05)

        # sort by best available balance
        def _bal(r: dict[str, Any]) -> float:
            v = r.get("balance_pt_onchain")
            if v is None:
                v = r.get("balance_pt")
            return float(v or 0.0)

        rows_out.sort(key=_bal, reverse=True)
        for i, row in enumerate(rows_out, start=1):
            row["rank"] = i

        top5 = sum(_bal(r) for r in rows_out[:5])
        top10 = sum(_bal(r) for r in rows_out[:10])
        out = {
            "pt": PT,
            "market": MARKET,
            "total_supply_pt": supply,
            "n_listed": len(rows_out),
            "top5_share_pct": 100.0 * top5 / supply if supply else None,
            "top10_share_pct": 100.0 * top10 / supply if supply else None,
            "holders": rows_out,
            "note": (
                "Ranked PT ERC-20 balances. Pendle market address is AMM inventory, "
                "not an EOA whale. Arbiscan table can lag slightly vs on-chain verify."
            ),
        }
        path = cache_write("pt_top_holders", out, meta={"source": source, "top_n": top_n})
        return PullResult(True, source, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        return PullResult(False, source, utc_now_iso(), error=str(exc))


# ---------------------------------------------------------------------------
# Risk-free: FRED DTB3
# ---------------------------------------------------------------------------

def fetch_tbill_dtb3(sess: requests.Session | None = None) -> PullResult:
    """3-month T-bill secondary market rate.

    Primary: FRED series DTB3 (CSV download).
    Fallback: Yahoo Finance ^IRX (13-week T-bill discount), clearly labeled —
    used only when FRED is unreachable so vs-T-bill columns are not blank.
    """
    sess = sess or _session()
    errors: list[str] = []

    fred_url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    try:
        resp = _request(
            sess, "GET", fred_url, params={"id": "DTB3"}, timeout=25, retries=1
        )
        if resp.status_code != 200:
            errors.append(f"FRED DTB3 -> {resp.status_code}")
        else:
            lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
            latest = None
            for line in reversed(lines[1:]):
                parts = line.split(",")
                if len(parts) >= 2 and parts[1] not in (".", ""):
                    latest = {"date": parts[0], "dtb3_pct": float(parts[1])}
                    break
            if latest is None:
                errors.append("FRED DTB3: no numeric observation")
            else:
                out = {
                    "series": "DTB3",
                    "source_kind": "fred",
                    "date": latest["date"],
                    "rate_pct": latest["dtb3_pct"],
                    "rate_decimal": latest["dtb3_pct"] / 100.0,
                    "raw_tail": lines[-5:],
                }
                path = cache_write("fred_dtb3", out, meta={"source": fred_url})
                return PullResult(True, fred_url, utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"FRED DTB3: {exc}")

    # Fallback: CBOE 13-week T-bill (^IRX) via Yahoo chart API
    yahoo_url = "https://query1.finance.yahoo.com/v8/finance/chart/%5EIRX"
    try:
        resp = _request(
            sess,
            "GET",
            yahoo_url,
            params={"range": "10d", "interval": "1d"},
            timeout=20,
            retries=2,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if resp.status_code != 200:
            errors.append(f"Yahoo ^IRX -> {resp.status_code}")
        else:
            payload = resp.json()
            result = ((payload.get("chart") or {}).get("result") or [None])[0] or {}
            meta = result.get("meta") or {}
            rate = meta.get("regularMarketPrice")
            timestamps = result.get("timestamp") or []
            closes = ((result.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
            dated = None
            for ts, close in zip(reversed(timestamps), reversed(closes)):
                if close is not None:
                    dated = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
                    rate = float(close)
                    break
            if rate is None:
                errors.append("Yahoo ^IRX: no price")
            else:
                out = {
                    "series": "IRX_13W_TBILL",
                    "source_kind": "yahoo_irx_fallback",
                    "date": dated or utc_now().strftime("%Y-%m-%d"),
                    "rate_pct": float(rate),
                    "rate_decimal": float(rate) / 100.0,
                    "note": (
                        "FRED DTB3 unreachable; using Yahoo ^IRX (13-week T-bill discount) "
                        "as risk-free proxy. Prefer FRED when available."
                    ),
                    "fred_errors": errors,
                }
                path = cache_write("fred_dtb3", out, meta={"source": yahoo_url, "fallback": True})
                return PullResult(True, yahoo_url + " (fallback)", utc_now_iso(), out, cache_path=str(path))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Yahoo ^IRX: {exc}")

    return PullResult(
        False,
        "FRED DTB3 / ^IRX fallback",
        utc_now_iso(),
        error="; ".join(errors) if errors else "unknown T-bill pull failure",
    )


# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------

def returns_ladder(
    entry_rows: list[dict[str, Any]],
    exit_rows: list[dict[str, Any]] | None,
    *,
    days: float,
    underlying_apy: float | None,
    tbill_apy: float | None,
) -> pd.DataFrame:
    exit_by_size = {int(r["size_usd"]): r for r in (exit_rows or [])}
    rows: list[dict[str, Any]] = []
    for e in entry_rows:
        size = int(e["size_usd"])
        x = exit_by_size.get(size, {})
        entry_bp = e.get("price_impact_bp")
        exit_bp = x.get("price_impact_bp")
        fixed = e.get("fixed_apy_formula")
        # Net APY after entry+exit: reduce terminal payoff by exit cost fraction
        # If exit_bp is impact on unwind today, annualise roughly for early-exit net.
        net_after_entry_exit = None
        if fixed is not None and exit_bp is not None and days > 0:
            exit_frac = abs(float(exit_bp)) / 10_000.0
            # Holding to maturity: exit at maturity is separate (DEX/queue), not Pendle PT exit.
            # For early-exit net APR approximation:
            net_after_entry_exit = (1.0 + fixed) * (1.0 - exit_frac) ** (365.0 / days) - 1.0

        pnl_to_maturity = None
        if e.get("ok") and e.get("pt_out") is not None and e.get("usdc_in") is not None:
            # Assume 1 PT redeems to ~1 accounting dollar at maturity (USDai unit);
            # scale by current NAV of sUSDai path is complex — use PT notional = pt_out * 1.0 USD unit
            # P&L vs USDC spent: pt_out - usdc_in if PT redeems $1; better: use fixed APY cash growth
            if fixed is not None:
                pnl_to_maturity = float(e["usdc_in"]) * ((1.0 + fixed) ** (days / 365.0) - 1.0)

        rows.append(
            {
                "size_usd": size,
                "entry_ok": e.get("ok"),
                "entry_bp": entry_bp,
                "pt_effective": e.get("pt_effective"),
                "fixed_apy_after_entry": fixed,
                "effective_apy_sdk": e.get("effective_apy_sdk"),
                "exit_ok": x.get("ok"),
                "exit_bp": exit_bp,
                "net_apy_after_entry_and_early_exit": net_after_entry_exit,
                "pnl_usd_to_maturity_hold": pnl_to_maturity,
                "vs_underlying_apy": None
                if fixed is None or underlying_apy is None
                else fixed - underlying_apy,
                "vs_tbill_apy": None if fixed is None or tbill_apy is None else fixed - tbill_apy,
                "entry_error": e.get("error"),
                "exit_error": x.get("error"),
            }
        )
    return pd.DataFrame(rows)


def breakeven_exit_bp(
    fixed_apy: float,
    *,
    underlying_apy: float | None,
    tbill_apy: float | None,
    days: float,
) -> dict[str, float | None]:
    """Exit cost (bp) where edge over holding / T-bills is wiped if forced to exit now.

    Using: net ≈ (1+fixed)*(1-exit_frac)^(365/d) - 1  set equal to benchmark.
    => 1-exit_frac = ((1+bench)/(1+fixed))^(d/365)
    """
    def _be(bench: float | None) -> float | None:
        if bench is None or days <= 0 or fixed_apy <= -0.999:
            return None
        ratio = (1.0 + bench) / (1.0 + fixed_apy)
        if ratio <= 0:
            return None
        keep = ratio ** (days / 365.0)
        exit_frac = 1.0 - keep
        return exit_frac * 10_000.0

    return {
        "breakeven_exit_bp_vs_underlying": _be(underlying_apy),
        "breakeven_exit_bp_vs_tbill": _be(tbill_apy),
        "days": days,
        "fixed_apy": fixed_apy,
    }


def capacity_table(
    *,
    entry_rows: list[dict[str, Any]],
    max_routable: dict[str, Any] | None,
    pool_liquidity_usd: float | None,
    pendle_share: float | None,
    maturity_exits: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    def largest_under(bp: float) -> int | None:
        ok = [
            int(r["size_usd"])
            for r in entry_rows
            if r.get("ok") and r.get("price_impact_bp") is not None and abs(r["price_impact_bp"]) <= bp
        ]
        return max(ok) if ok else None

    book_25 = BOOK_NAV_USD * ISSUER_CAP

    # Exit capacity on expiry: largest size with |best_cost| < 1%
    expiry_cap = None
    if maturity_exits:
        ok_sizes = [
            int(r["size_usd"])
            for r in maturity_exits
            if r.get("best_cost_vs_size") is not None and abs(r["best_cost_vs_size"]) < 0.01
        ]
        expiry_cap = max(ok_sizes) if ok_sizes else None

    return {
        "largest_entry_lt_25bp": largest_under(25),
        "largest_entry_lt_50bp": largest_under(50),
        "max_routable_lt_100bp": None if not max_routable else (max_routable.get("best") or {}).get("size_usd"),
        "size_at_25pct_book": book_25,
        "base_size_usd": BASE_SIZE_USD,
        "pool_liquidity_usd": pool_liquidity_usd,
        "pendle_share_of_susdai": pendle_share,
        "expiry_day_dex_capacity_lt_1pct": expiry_cap,
        "borrow_funding": "not binding (unlevered cash PT)",
    }


def stress_table(
    *,
    sizes: list[int],
    entry_by_size: dict[int, dict[str, Any]],
    days: float,
    implied_apy: float | None,
    pt_usd: float | None,
    yield_range: dict[str, Any] | None,
    nav_per_share: float | None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    yr_min = (yield_range or {}).get("min")
    yr_max = (yield_range or {}).get("max")

    for size in sizes:
        e = entry_by_size.get(size) or {}
        if not e.get("ok"):
            rows.append(
                {
                    "scenario": "quotes_unavailable",
                    "size_usd": size,
                    "pnl_usd": None,
                    "behaviour": "entry quote failed — cannot stress this size",
                    "management": "skip size / refresh quotes",
                }
            )
            continue
        pt_out = float(e["pt_out"])
        usdc_in = float(e["usdc_in"])
        pt_eff = e.get("pt_effective")
        fixed = e.get("fixed_apy_formula")

        # a) NAV losses pass through 1:1 on maturity payoff if PT redeems into impaired underlying
        for loss in (0.02, 0.05, 0.10):
            # Maturity value of PT ≈ pt_out * (1-loss) in dollar terms if accounting unit impaired
            maturity_val = pt_out * (1.0 - loss)
            pnl = maturity_val - usdc_in
            # MTM before maturity: scale current PT USD by same NAV shock (pass-through assumption)
            mtm = None
            if pt_usd is not None:
                mtm = pt_out * pt_usd * (1.0 - loss) - usdc_in
            rows.append(
                {
                    "scenario": f"nav_loss_{int(loss*100)}pct",
                    "size_usd": size,
                    "pnl_usd": pnl,
                    "behaviour": (
                        f"Maturity P&L ${pnl:,.0f}; mark-to-market proxy ${mtm:,.0f}"
                        if mtm is not None
                        else f"Maturity P&L ${pnl:,.0f} (1:1 NAV pass-through)"
                    ),
                    "management": "Cut size / exit if NAV dislocation or issuer stress; hold only if credit thesis intact",
                }
            )

        # b) implied APY spikes — PT MTM
        if implied_apy is not None and pt_eff is not None and days > 0:
            for new_i in (0.20, 0.30):
                pt_new = 1.0 / ((1.0 + new_i) ** (days / 365.0))
                # value of holdings ≈ pt_out * pt_new (in $ units)
                mtm_pnl = pt_out * pt_new - usdc_in
                outside = False
                if yr_max is not None and new_i > float(yr_max):
                    outside = True
                if yr_min is not None and new_i < float(yr_min):
                    outside = True
                rows.append(
                    {
                        "scenario": f"implied_apy_to_{int(new_i*100)}pct",
                        "size_usd": size,
                        "pnl_usd": mtm_pnl,
                        "behaviour": (
                            f"PT MTM P&L ${mtm_pnl:,.0f} at {days:.0f}d; "
                            f"AMM yieldRange=[{yr_min},{yr_max}]; "
                            f"{'OUTSIDE range — AMM may not quote cleanly' if outside else 'inside range'}"
                        ),
                        "management": "Hold-to-maturity if credit OK (locks entry fixed APY); avoid adding; check range",
                    }
                )

        # c) sUSDai DEX 0.99 / 0.97 at expiry vs queue
        for px in (0.99, 0.97):
            # If sold on DEX at px per $1 NAV unit of redeemed underlying
            sold = pt_out * px - usdc_in
            queued = pt_out * 1.0 - usdc_in  # assume queue eventually pays par NAV unit
            rows.append(
                {
                    "scenario": f"expiry_dex_{px}",
                    "size_usd": size,
                    "pnl_usd": sold,
                    "behaviour": (
                        f"Sell on DEX P&L ${sold:,.0f} vs queue-to-par P&L ${queued:,.0f} "
                        f"(delta ${queued-sold:,.0f} for waiting)"
                    ),
                    "management": "Prefer queue if DEX << NAV and time allows; else DEX for certainty",
                }
            )

        # d) queue backlog in 30-day windows
        for windows in (1, 2, 3, 6):
            days_cash = windows * 30
            rows.append(
                {
                    "scenario": f"queue_{windows}_windows",
                    "size_usd": size,
                    "pnl_usd": None,
                    "behaviour": (
                        f"Cash delayed ~{days_cash} days after maturity redeem request "
                        f"({windows}×30d windows). Funding/opportunity cost, not PT mark."
                    ),
                    "management": "Size for liquidity needs; pre-plan USDC buffer; do not lever",
                }
            )

    return pd.DataFrame(rows)


def gap_stats(hist_df: pd.DataFrame) -> dict[str, Any]:
    if hist_df.empty or "gap" not in hist_df.columns:
        return {"error": "no history"}
    g = hist_df.dropna(subset=["gap"])
    if g.empty:
        return {"error": "no gap observations"}
    return {
        "n_days": int(len(g)),
        "pct_days_gap_ge_2pp": float((g["gap"] >= 0.02).mean()),
        "mean_gap": float(g["gap"].mean()),
        "median_gap": float(g["gap"].median()),
        "last_gap": float(g.iloc[-1]["gap"]),
        "last_implied": float(g.iloc[-1]["impliedApy"]),
        "last_underlying": float(g.iloc[-1]["underlyingApy"]),
    }


def plot_gap_history(hist_df: pd.DataFrame, out_path: Path | None = None) -> Path | None:
    if hist_df.empty:
        return None
    import matplotlib.pyplot as plt

    _ensure_cache_dir()
    out_path = out_path or (CACHE_DIR / "gap_history.png")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(hist_df["timestamp"], hist_df["impliedApy"] * 100, label="Implied APY %")
    ax.plot(hist_df["timestamp"], hist_df["underlyingApy"] * 100, label="Underlying APY %")
    ax.fill_between(
        hist_df["timestamp"],
        hist_df["underlyingApy"] * 100,
        hist_df["impliedApy"] * 100,
        alpha=0.15,
        label="Gap",
    )
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title("PT-sUSDai (Feb 2027) — implied vs underlying APY")
    ax.set_ylabel("%")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Orchestrator for the notebook
# ---------------------------------------------------------------------------

@dataclass
class SusdaiBundle:
    snapshot: PullResult
    history: PullResult
    entry: PullResult
    early_exit: PullResult
    max_routable: PullResult
    maturity_exit: PullResult
    onchain: PullResult
    tbill: PullResult
    hist_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    returns_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    stress_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    capacity: dict[str, Any] = field(default_factory=dict)
    breakevens: dict[str, Any] = field(default_factory=dict)
    gap_summary: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def run_all(*, include_max_routable: bool = True) -> SusdaiBundle:
    sess = _session()
    failures: list[str] = []

    snap = fetch_market_snapshot(sess)
    if not snap.ok:
        failures.append(f"snapshot: {snap.error}")
    hist = fetch_market_history(sess)
    if not hist.ok:
        failures.append(f"history: {hist.error}")
    hist_df = history_frame(hist)

    pt_usd = None
    susdai_usd = None
    if snap.ok and snap.data:
        pt_usd = snap.data.get("pt_usd") or snap.data.get("pt_to_underlying")
        susdai_usd = snap.data.get("susdai_usd") or snap.data.get("nav_hint")

    entry = fetch_entry_quotes(QUOTE_SIZES_USD, sess=sess)
    if not entry.ok:
        failures.append(f"entry quotes: {entry.error}")

    early = fetch_early_exit_quotes(QUOTE_SIZES_USD, pt_usd=pt_usd, sess=sess)
    if not early.ok:
        failures.append(f"early exit quotes: {early.error}")

    max_r = (
        find_max_routable_entry(sess=sess)
        if include_max_routable
        else PullResult(False, "max_routable", utc_now_iso(), error="skipped")
    )
    if include_max_routable and not max_r.ok:
        failures.append(f"max routable: {max_r.error}")

    # Prefer on-chain NAV for maturity sizing if price missing
    onchain = fetch_onchain()
    if not onchain.ok:
        failures.append(f"onchain: {onchain.error}")
    if susdai_usd is None and onchain.ok and onchain.data:
        susdai_usd = onchain.data.get("nav_per_share")

    maturity = fetch_maturity_exit_quotes(QUOTE_SIZES_USD, susdai_usd=susdai_usd, sess=sess)
    if not maturity.ok:
        failures.append(f"maturity exits: {maturity.error}")
    elif isinstance(maturity.data, list):
        if all(not r.get("odos_ok") for r in maturity.data):
            err = next((r.get("odos_error") for r in maturity.data if r.get("odos_error")), "unknown")
            failures.append(f"odos maturity exits failed for all sizes: {str(err)[:160]}")
        if all(not r.get("kyber_ok") for r in maturity.data):
            err = next((r.get("kyber_error") for r in maturity.data if r.get("kyber_error")), "unknown")
            failures.append(f"kyber maturity exits failed for all sizes: {str(err)[:160]}")

    tbill = fetch_tbill_dtb3(sess)
    if not tbill.ok:
        failures.append(f"tbill: {tbill.error}")

    days = days_to_maturity()
    u_avg_30 = underlying_avg_apy(hist_df, 30)
    u_avg_7 = underlying_avg_apy(hist_df, 7)
    underlying = u_avg_30 if u_avg_30 is not None else u_avg_7
    if underlying is None and snap.ok:
        underlying = snap.data.get("underlying_apy_spot")
        failures.append("underlying APY: using spot — 7d/30d avg unavailable or history failed")

    tbill_apy = tbill.data.get("rate_decimal") if tbill.ok and tbill.data else None
    if tbill.ok and tbill.data and tbill.data.get("source_kind") == "yahoo_irx_fallback":
        failures.append(
            "tbill: FRED DTB3 unreachable — using Yahoo ^IRX 13-week T-bill as risk-free proxy"
        )

    entry_rows = entry.data if entry.ok and isinstance(entry.data, list) else []
    exit_rows = early.data if early.ok and isinstance(early.data, list) else []
    returns_df = returns_ladder(
        entry_rows, exit_rows, days=days, underlying_apy=underlying, tbill_apy=tbill_apy
    )
    if not returns_df.empty:
        cache_write_csv("returns_ladder", returns_df)

    entry_by_size = {int(r["size_usd"]): r for r in entry_rows if r.get("ok")}
    # Breakeven at base size
    be: dict[str, Any] = {}
    base_entry = entry_by_size.get(int(BASE_SIZE_USD))
    if base_entry and base_entry.get("fixed_apy_formula") is not None:
        be = breakeven_exit_bp(
            float(base_entry["fixed_apy_formula"]),
            underlying_apy=underlying,
            tbill_apy=tbill_apy,
            days=days,
        )
    else:
        failures.append("breakeven: base $250k entry quote missing")

    pendle_share = onchain.data.get("pendle_share_of_supply") if onchain.ok and onchain.data else None
    pool_liq = snap.data.get("liquidity_usd") if snap.ok and snap.data else None
    capacity = capacity_table(
        entry_rows=entry_rows,
        max_routable=max_r.data if max_r.ok else None,
        pool_liquidity_usd=pool_liq,
        pendle_share=pendle_share,
        maturity_exits=maturity.data if maturity.ok else None,
    )

    implied = snap.data.get("implied_apy") if snap.ok and snap.data else None
    yield_range = snap.data.get("yield_range") if snap.ok and snap.data else None
    nav = onchain.data.get("nav_per_share") if onchain.ok and onchain.data else None
    stress_df = stress_table(
        sizes=[100_000, 250_000, 500_000],
        entry_by_size=entry_by_size,
        days=days,
        implied_apy=implied,
        pt_usd=pt_usd,
        yield_range=yield_range,
        nav_per_share=nav,
    )
    if not stress_df.empty:
        cache_write_csv("stress_scenarios", stress_df)

    gsum = gap_stats(hist_df)
    if hist_df is not None and not hist_df.empty:
        cache_write_csv("history_gap", hist_df)
        plot_gap_history(hist_df)

    return SusdaiBundle(
        snapshot=snap,
        history=hist,
        entry=entry,
        early_exit=early,
        max_routable=max_r,
        maturity_exit=maturity,
        onchain=onchain,
        tbill=tbill,
        hist_df=hist_df,
        returns_df=returns_df,
        stress_df=stress_df,
        capacity=capacity,
        breakevens=be,
        gap_summary=gsum,
        failures=failures,
    )


def headline_markdown(bundle: SusdaiBundle) -> str:
    lines: list[str] = []
    if bundle.failures:
        lines.append("_Data caveats:_ " + "; ".join(bundle.failures))
        lines.append("")

    days = days_to_maturity()
    lines.append(
        f"We buy Pendle **PT-sUSDai** on Arbitrum (expiry **25 Feb 2027**, **{days:.1f} days**), "
        f"**unlevered**, and hold to maturity. Working size is **${BASE_SIZE_USD:,.0f}** "
        f"(25% of a ${BOOK_NAV_USD:,.0f} book)."
    )
    lines.append("")

    if not bundle.returns_df.empty:
        base = bundle.returns_df.loc[bundle.returns_df["size_usd"] == int(BASE_SIZE_USD)]
        if not base.empty and bool(base.iloc[0]["entry_ok"]):
            r = base.iloc[0]
            fixed = r["fixed_apy_after_entry"]
            vs_u = r["vs_underlying_apy"]
            vs_t = r["vs_tbill_apy"]
            pnl = r["pnl_usd_to_maturity_hold"]
            entry_bp = r.get("entry_bp")
            if fixed is None:
                lines.append("At base size, fixed APY is unavailable from the live quote.")
            else:
                entry_txt = (
                    f"Entry costs **{float(entry_bp):.1f} bp** of impact. "
                    if entry_bp is not None and not (isinstance(entry_bp, float) and entry_bp != entry_bp)
                    else ""
                )
                bit = (
                    f"{entry_txt}Locked fixed APY after entry is **{fixed*100:.2f}%**"
                )
                if vs_u is not None:
                    bit += f" (**{vs_u*100:.2f}pp** over 30d-avg sUSDai)"
                if vs_t is not None:
                    bit += f" and **{vs_t*100:.2f}pp** over 3m T-bills"
                if pnl is not None:
                    bit += f". Expected dollar P&L to maturity ≈ **${pnl:,.0f}** if redemption is clean."
                else:
                    bit += "."
                lines.append(bit)
        else:
            lines.append("Base-size entry quote failed — returns not available.")
    else:
        lines.append("Returns unavailable — entry quotes failed.")

    lines.append("")
    cap = bundle.capacity
    pool_liq = cap.get("pool_liquidity_usd")
    pool_s = "n/a" if pool_liq is None else f"${float(pool_liq):,.0f}"
    lines.append(
        f"Capacity: base **${cap.get('size_at_25pct_book', BASE_SIZE_USD):,.0f}**; "
        f"pool liquidity ≈ {pool_s}; "
        f"largest quoted entry <25 bp = {cap.get('largest_entry_lt_25bp')}; "
        f"max routable ≈ {cap.get('max_routable_lt_100bp')}. "
        f"Borrow/funding is **not binding**."
    )
    if cap.get("pendle_share_of_susdai") is not None:
        lines.append(
            f"Pendle currently holds ≈ **{cap['pendle_share_of_susdai']*100:.1f}%** of sUSDai supply."
        )

    lines.append("")
    g = bundle.gap_summary
    if "error" not in g:
        lines.append(
            f"The implied−underlying gap has been ≥ 2pp on **{g['pct_days_gap_ge_2pp']*100:.0f}%** of days "
            f"since listing (mean gap {g['mean_gap']*100:.2f}pp)."
        )

    lines.append("")
    lines.append(
        "Main risks are **USD.AI / sUSDai credit** and **30-day unstake windows** at maturity. "
        "Early-exit APR near maturity is **not yet backtested** — treat hold-to-maturity as the base case."
    )
    return "\n".join(lines)
