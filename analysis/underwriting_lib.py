"""Reusable Pendle PT underwriting helpers.

Pass a (chain_id, market_address) and get the same breakdown every time.
Issuer-specific facts that Pendle does not expose belong in MARKET_OVERLAYS.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

PENDLE_BASE = "https://api-v2.pendle.finance/core"
PAGE_LIMIT = 100
REQUEST_TIMEOUT_S = 60
QUOTE_RECEIVER = "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045"  # dummy; quotes only

CHAIN_NAMES = {
    1: "Ethereum",
    10: "Optimism",
    56: "BNB",
    143: "Monad",
    146: "Sonic",
    196: "X Layer",
    999: "HyperEVM",
    4663: "Robinhood Chain",
    5000: "Mantle",
    8453: "Base",
    9745: "Plasma",
    42161: "Arbitrum",
    43114: "Avalanche",
    59144: "Linea",
    80094: "Berachain",
}

USDC_BY_CHAIN = {
    1: "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
    143: "0x754704Bc059F8C67012fEd69BC8A327a5aafb603",
    42161: "0xaf88d065e77c8cC2239327C5EDb3A432268e5831",
    8453: "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
    56: "0x8AC76a51cc950d9822D68b83fE1Ad97B32Cd580d",
    10: "0x0b2C639c533813f4Aa9D7837CAf62653d097Ff85",
    146: "0x29219dd400f2Bf60E5a23d13Be72B486D4038894",
}

RPC_BY_CHAIN = {
    1: "https://ethereum.publicnode.com",
    143: "https://rpc.monad.xyz",
    42161: "https://arb1.arbitrum.io/rpc",
    8453: "https://mainnet.base.org",
    56: "https://bsc-dataseed.binance.org",
    10: "https://mainnet.optimism.io",
}

TRADE_SIZES_USD = (100_000, 250_000, 500_000)

# Defaults used for pass/fail. Tune in the notebook if needed.
PASS_MIN_DAYS = 30
PASS_IDEAL_DAYS = 60
PASS_MIN_LIQUIDITY_USD = 1_000_000
PASS_MIN_GAP = 0.02
PASS_MAX_UNDERLYING_APY = 0.15  # yield sanity / hard yield cap
PASS_MAX_ENTRY_IMPACT = 0.01  # |priceImpact| at chosen size
PASS_MAX_EXIT_IMPACT = 0.01  # <1% exit cost at size
PASS_MAX_TVL_DRAWDOWN_30D = -0.40
PASS_MAX_PENDLE_SHARE = 0.40  # concentration flag above 30–40%
PASS_WARN_PENDLE_SHARE = 0.30
PASS_MAX_DEX_NAV_DISLOCATION = 0.05
PASS_MIN_ISSUER_TRACK_RECORD_DAYS = 180
PASS_MAX_BOOK_SHARE = 0.25  # issuer sleeve ≤ 25% of strategy book
TBILL_APY = 0.037  # ~3.7% cash benchmark; override in notebook if needed


def _session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": "pt-strategy/0.1 (+underwriting)",
            "Accept": "application/json",
        }
    )
    return sess


def _strip_asset_id(asset_id: str | None) -> str | None:
    if not asset_id:
        return None
    return asset_id.split("-", 1)[-1]


def summarise_points(points: list[dict[str, Any]] | None, category_ids: list[str] | None) -> tuple[bool, str]:
    cats = category_ids or []
    items = points or []
    tagged = "points" in cats
    has_programme = bool(items) or tagged
    if not items:
        return has_programme, "points category only" if tagged else ""

    parts: list[str] = []
    for p in items:
        key = p.get("key") or "unknown"
        typ = p.get("type") or ""
        value = p.get("value")
        asset = p.get("pendleAsset") or "basic"
        if typ == "multiplier":
            parts.append(f"{key} {value}x ({asset})")
        elif typ == "points-per-asset":
            parts.append(f"{key}: {value}/asset ({asset})")
        else:
            parts.append(f"{key}: {value} ({typ or 'n/a'}, {asset})")
    return True, "; ".join(parts)


def fetch_all_markets(sess: requests.Session | None = None) -> list[dict[str, Any]]:
    sess = sess or _session()
    markets: list[dict[str, Any]] = []
    skip = 0
    total: int | None = None
    while True:
        resp = _request_with_retries(
            sess,
            "GET",
            f"{PENDLE_BASE}/v2/markets/all",
            params={"limit": PAGE_LIMIT, "skip": skip},
            retries=6,
        )
        resp.raise_for_status()
        payload = resp.json()
        page = payload.get("results") or []
        total = int(payload.get("total", total if total is not None else len(page)))
        markets.extend(page)
        if not page or len(markets) >= total:
            break
        skip += PAGE_LIMIT
    return markets


def get_market(
    chain_id: int,
    market_address: str,
    markets: list[dict[str, Any]] | None = None,
    sess: requests.Session | None = None,
) -> dict[str, Any]:
    markets = markets if markets is not None else fetch_all_markets(sess)
    addr = market_address.lower()
    for m in markets:
        if m.get("chainId") == chain_id and str(m.get("address", "")).lower() == addr:
            return m
    raise ValueError(f"Market not found: chain={chain_id} address={market_address}")


def fetch_swapping_prices(
    chain_id: int, market_address: str, sess: requests.Session | None = None
) -> dict[str, Any]:
    sess = sess or _session()
    resp = _request_with_retries(
        sess,
        "GET",
        f"{PENDLE_BASE}/v1/sdk/{chain_id}/markets/{market_address}/swapping-prices",
        retries=6,
    )
    resp.raise_for_status()
    return resp.json()


def _request_with_retries(
    sess: requests.Session,
    method: str,
    url: str,
    *,
    retries: int = 4,
    **kwargs: Any,
) -> requests.Response:
    last: requests.Response | None = None
    for attempt in range(retries):
        last = sess.request(method, url, timeout=REQUEST_TIMEOUT_S, **kwargs)
        if last.status_code != 429:
            return last
        time.sleep(1.5 * (attempt + 1))
    assert last is not None
    return last


def fetch_prices(asset_ids: list[str], sess: requests.Session | None = None) -> dict[str, float]:
    sess = sess or _session()
    if not asset_ids:
        return {}
    resp = _request_with_retries(
        sess,
        "GET",
        f"{PENDLE_BASE}/v1/prices/assets",
        params={"ids": ",".join(asset_ids)},
    )
    if resp.status_code == 429:
        return {}
    resp.raise_for_status()
    payload = resp.json()
    return {k: float(v) for k, v in (payload.get("prices") or {}).items()}


def fetch_market_history(
    chain_id: int,
    market_address: str,
    time_frame: str = "day",
    sess: requests.Session | None = None,
) -> list[dict[str, Any]]:
    sess = sess or _session()
    resp = _request_with_retries(
        sess,
        "GET",
        f"{PENDLE_BASE}/v3/{chain_id}/markets/{market_address}/historical-data",
        params={"time_frame": time_frame},
        retries=6,
    )
    resp.raise_for_status()
    return list((resp.json() or {}).get("results") or [])


def convert_quote(
    chain_id: int,
    token_in: str,
    amount_wei: int,
    token_out: str,
    *,
    slippage: float = 0.005,
    enable_aggregator: bool = True,
    sess: requests.Session | None = None,
) -> dict[str, Any]:
    sess = sess or _session()
    resp = _request_with_retries(
        sess,
        "POST",
        f"{PENDLE_BASE}/v3/sdk/{chain_id}/convert",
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
        raise RuntimeError(f"convert failed ({resp.status_code}): {resp.text[:400]}")
    return resp.json()


def _best_route(payload: dict[str, Any]) -> dict[str, Any]:
    routes = payload.get("routes") or []
    if not routes:
        raise RuntimeError("convert returned no routes")
    return routes[0]


def eth_call(rpc_url: str, to: str, data: str) -> str | None:
    resp = requests.post(
        rpc_url,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "eth_call",
            "params": [{"to": to, "data": data}, "latest"],
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    result = resp.json().get("result")
    if not result or result == "0x":
        return None
    return result


def erc20_decimals(chain_id: int, token: str) -> int:
    rpc = RPC_BY_CHAIN.get(chain_id)
    if not rpc:
        return 18
    raw = eth_call(rpc, token, "0x313ce567")  # decimals()
    if not raw:
        return 18
    return int(raw, 16)


def erc20_total_supply(chain_id: int, token: str) -> float | None:
    rpc = RPC_BY_CHAIN.get(chain_id)
    if not rpc:
        return None
    raw = eth_call(rpc, token, "0x18160ddd")  # totalSupply()
    if not raw:
        return None
    decimals = erc20_decimals(chain_id, token)
    return int(raw, 16) / (10**decimals)


@dataclass
class MarketOverlay:
    """Issuer facts Pendle does not expose cleanly + hand scores for tier-2 checks.

    Hand-score fields use PASS / WEAK / FAIL (or None → REVIEW).
    """

    points_season_end: str | None = None  # ISO date YYYY-MM-DD
    issuer_points_multiplier_docs: float | None = None
    points_live_token: bool | None = None
    redemption_buffer_notes: str | None = None
    secondary_exit_notes: str | None = None  # e.g. Uniswap depth / non-Pendle USDC routes
    issuer_live_since: str | None = None  # ISO date YYYY-MM-DD for track-record rule
    past_depegs_or_gated_withdrawals: bool | None = None  # True = failed track record
    # Hand-scored underwriting (tier 2)
    credit_transparency: str | None = None
    credit_transparency_note: str | None = None
    exit_path_score: str | None = None
    exit_path_note: str | None = None
    points_quality: str | None = None
    points_quality_note: str | None = None
    contract_risk: str | None = None
    contract_risk_note: str | None = None
    book_nav_usd: float | None = None  # total strategy book for issuer-cap check
    key_risk: str | None = None
    notes: str | None = None


@dataclass
class UnderwriteResult:
    chain_id: int
    market_address: str
    name: str
    protocol: str | None
    snapshot: dict[str, Any] = field(default_factory=dict)
    locked_return: pd.DataFrame = field(default_factory=pd.DataFrame)
    exit_path: dict[str, Any] = field(default_factory=dict)
    credit: dict[str, Any] = field(default_factory=dict)
    incentive: dict[str, Any] = field(default_factory=dict)
    checks: pd.DataFrame = field(default_factory=pd.DataFrame)  # combined view
    hard_filters: pd.DataFrame = field(default_factory=pd.DataFrame)
    underwriting_checks: pd.DataFrame = field(default_factory=pd.DataFrame)
    recommended_size_usd: float | None = None
    key_risk: str | None = None
    hard_tier: str = "REVIEW"
    underwriting_tier: str = "REVIEW"
    overall: str = "REVIEW"


def build_snapshot(
    market: dict[str, Any],
    *,
    now: datetime | None = None,
    sess: requests.Session | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    sess = sess or _session()
    details = market.get("details") or {}
    cats = market.get("categoryIds") or []
    has_points, points_summary = summarise_points(market.get("points"), cats)
    expiry = datetime.fromisoformat(market["expiry"].replace("Z", "+00:00"))
    days = (expiry - now).total_seconds() / 86400.0
    implied = float(details.get("impliedApy") or 0)
    underlying = float(details.get("underlyingApy") or 0)
    gap = implied - underlying

    prices = fetch_swapping_prices(market["chainId"], market["address"], sess=sess)
    pt_price = float(prices.get("ptToUnderlyingTokenRate") or 0)

    asset_ids = [x for x in [market.get("pt"), market.get("underlyingAsset")] if x]
    usd_prices = fetch_prices(asset_ids, sess=sess)
    pt_usd = usd_prices.get(market.get("pt") or "", None)
    if pt_usd is None and pt_price:
        # Fallback when the prices endpoint rate-limits: PT in underlying units.
        pt_usd = pt_price

    return {
        "name": market.get("name"),
        "protocol": market.get("protocol"),
        "chain_id": market.get("chainId"),
        "chain": CHAIN_NAMES.get(market.get("chainId"), str(market.get("chainId"))),
        "market": market.get("address"),
        "expiry": expiry,
        "days_to_maturity": days,
        "implied_apy": implied,
        "underlying_apy": underlying,
        "gap": gap,
        "pool_liquidity_usd": float(details.get("liquidity") or 0),
        "total_tvl_usd": float(details.get("totalTvl") or 0),
        "pt_price_vs_underlying": pt_price,
        "pt_price_usd": pt_usd,
        "has_points_programme": has_points,
        "points_summary": points_summary,
        "points_raw": market.get("points") or [],
        "pt": _strip_asset_id(market.get("pt")),
        "underlying_asset": _strip_asset_id(market.get("underlyingAsset")),
        "accounting_asset": _strip_asset_id(market.get("accountingAsset")),
        "market_info": market.get("marketInfo") or {},
        "details": details,
    }


def quote_locked_returns(
    snapshot: dict[str, Any],
    sizes_usd: tuple[int, ...] = TRADE_SIZES_USD,
    sess: requests.Session | None = None,
) -> pd.DataFrame:
    sess = sess or _session()
    chain_id = int(snapshot["chain_id"])
    usdc = USDC_BY_CHAIN.get(chain_id)
    pt = snapshot["pt"]
    if not usdc or not pt:
        return pd.DataFrame()

    pt_decimals = erc20_decimals(chain_id, pt)
    rows: list[dict[str, Any]] = []
    for size in sizes_usd:
        amount_wei = int(size * 1_000_000)  # Circle USDC is 6 decimals on the chains we quote
        try:
            payload = convert_quote(chain_id, usdc, amount_wei, pt, sess=sess)
            route = _best_route(payload)
            data = route.get("data") or {}
            out = (route.get("outputs") or [{}])[0]
            pt_out = int(out.get("amount") or 0) / (10**pt_decimals)
            impact = float(data.get("priceImpact") or 0)
            eff = data.get("effectiveApy")
            days = float(snapshot.get("days_to_maturity") or 0)
            # Cash Net APR from fill — independent of Pendle UI / effectiveApy stack.
            fixed_apy = None
            if pt_out > 0 and size > 0 and days > 0:
                fixed_apy = (pt_out / float(size)) ** (365.0 / days) - 1.0
            rows.append(
                {
                    "size_usd": size,
                    "pt_out": pt_out,
                    "fixed_apy_formula": fixed_apy,
                    "effective_apy": float(eff) if eff is not None else None,
                    "implied_apy_before": (data.get("impliedApy") or {}).get("before"),
                    "implied_apy_after": (data.get("impliedApy") or {}).get("after"),
                    "price_impact": impact,
                    "fee_usd": ((data.get("fee") or {}).get("usd")),
                    "aggregator": data.get("aggregatorType"),
                    "ok": True,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001 - surface quote failures in table
            rows.append(
                {
                    "size_usd": size,
                    "pt_out": None,
                    "fixed_apy_formula": None,
                    "effective_apy": None,
                    "implied_apy_before": None,
                    "implied_apy_after": None,
                    "price_impact": None,
                    "fee_usd": None,
                    "aggregator": None,
                    "ok": False,
                    "error": str(exc)[:240],
                }
            )
    return pd.DataFrame(rows)


def quote_exit_to_usdc(
    snapshot: dict[str, Any],
    sizes_usd: tuple[int, ...] = TRADE_SIZES_USD,
    sess: requests.Session | None = None,
) -> pd.DataFrame:
    """Quote PT exits.

    Prefer PT → USDC. If the aggregator cannot route to USDC (common for some
    yield tokens), fall back to PT → underlying so we still measure Pendle
    pool impact; the notebook flags that dollar exit then depends on issuer
    redemption.
    """
    sess = sess or _session()
    chain_id = int(snapshot["chain_id"])
    usdc = USDC_BY_CHAIN.get(chain_id)
    pt = snapshot["pt"]
    underlying = snapshot.get("underlying_asset")
    pt_usd = snapshot.get("pt_price_usd") or snapshot.get("pt_price_vs_underlying") or 1.0
    if not pt or not pt_usd:
        return pd.DataFrame()

    underlying_decimals = erc20_decimals(chain_id, underlying) if underlying else 18
    pt_decimals = erc20_decimals(chain_id, pt)

    rows: list[dict[str, Any]] = []
    for size in sizes_usd:
        pt_wei = int((size / float(pt_usd)) * (10**pt_decimals))
        row: dict[str, Any] = {
            "size_usd": size,
            "pt_in": pt_wei / (10**pt_decimals),
            "exit_token": None,
            "exit_amount": None,
            "usdc_out": None,
            "usdc_per_dollar_in": None,
            "price_impact": None,
            "fee_usd": None,
            "aggregator": None,
            "ok": False,
            "error": None,
        }

        # 1) Direct PT → USDC
        if usdc:
            try:
                payload = convert_quote(chain_id, pt, pt_wei, usdc, sess=sess, slippage=0.01)
                route = _best_route(payload)
                data = route.get("data") or {}
                out = (route.get("outputs") or [{}])[0]
                usdc_out = int(out.get("amount") or 0) / 1e6
                row.update(
                    {
                        "exit_token": "USDC",
                        "exit_amount": usdc_out,
                        "usdc_out": usdc_out,
                        "usdc_per_dollar_in": usdc_out / size if size else None,
                        "price_impact": float(data.get("priceImpact") or 0),
                        "fee_usd": ((data.get("fee") or {}).get("usd")),
                        "aggregator": data.get("aggregatorType"),
                        "ok": True,
                        "error": None,
                    }
                )
                rows.append(row)
                continue
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"USDC route: {str(exc)[:160]}"

        # 2) Fallback PT → underlying (Pendle pool only)
        if underlying:
            try:
                payload = convert_quote(
                    chain_id,
                    pt,
                    pt_wei,
                    underlying,
                    sess=sess,
                    slippage=0.01,
                    enable_aggregator=False,
                )
                route = _best_route(payload)
                data = route.get("data") or {}
                out = (route.get("outputs") or [{}])[0]
                amt = int(out.get("amount") or 0) / (10**underlying_decimals)
                row.update(
                    {
                        "exit_token": "underlying",
                        "exit_amount": amt,
                        "price_impact": float(data.get("priceImpact") or 0),
                        "fee_usd": ((data.get("fee") or {}).get("usd")),
                        "aggregator": data.get("aggregatorType"),
                        "ok": True,
                        "error": (row.get("error") or "") + " | fell back to underlying",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                row["error"] = (row.get("error") or "") + f" | underlying: {str(exc)[:160]}"
                row["ok"] = False

        rows.append(row)
    return pd.DataFrame(rows)


def build_exit_path(
    snapshot: dict[str, Any],
    *,
    overlay: MarketOverlay | None = None,
    sess: requests.Session | None = None,
) -> dict[str, Any]:
    info = snapshot.get("market_info") or {}
    withdrawal = info.get("withdrawal") or {}
    deposit = info.get("deposit") or {}
    exit_quotes = quote_exit_to_usdc(snapshot, sess=sess)
    return {
        "withdrawal_description": withdrawal.get("description"),
        "withdrawal_url": withdrawal.get("url"),
        "deposit_description": deposit.get("description"),
        "deposit_url": deposit.get("url"),
        "redemption_buffer_notes": (overlay.redemption_buffer_notes if overlay else None),
        "secondary_exit_notes": (overlay.secondary_exit_notes if overlay else None),
        "exit_quotes": exit_quotes,
    }


def build_credit(
    snapshot: dict[str, Any],
    market: dict[str, Any],
    *,
    overlay: MarketOverlay | None = None,
    sess: requests.Session | None = None,
) -> dict[str, Any]:
    sess = sess or _session()
    info = snapshot.get("market_info") or {}
    history = fetch_market_history(snapshot["chain_id"], snapshot["market"], sess=sess)
    hist_df = pd.DataFrame(history)
    tvl_now = snapshot.get("total_tvl_usd")
    tvl_30d_ago = None
    tvl_change_30d = None
    if not hist_df.empty and "tvl" in hist_df.columns:
        hist_df = hist_df.sort_values("timestamp")
        tvl_now = float(hist_df.iloc[-1]["tvl"])
        if len(hist_df) >= 31:
            tvl_30d_ago = float(hist_df.iloc[-31]["tvl"])
        elif len(hist_df) >= 2:
            tvl_30d_ago = float(hist_df.iloc[0]["tvl"])
        if tvl_30d_ago and tvl_30d_ago > 0:
            tvl_change_30d = tvl_now / tvl_30d_ago - 1.0

    conversion = info.get("conversionRate") or {}
    nav_rate = conversion.get("rate")  # underlying shares -> accounting units
    underlying_id = market.get("underlyingAsset")
    prices = fetch_prices([underlying_id] if underlying_id else [], sess=sess)
    market_price = prices.get(underlying_id or "") if underlying_id else None
    # If NAV rate is accounting units per 1 underlying share and accounting ~ $1,
    # dislocation ≈ market_price / nav_rate - 1
    dex_vs_nav = None
    if market_price is not None and nav_rate:
        dex_vs_nav = float(market_price) / float(nav_rate) - 1.0

    underlying = snapshot.get("underlying_asset")
    total_supply = (
        erc20_total_supply(int(snapshot["chain_id"]), underlying) if underlying else None
    )
    details = snapshot.get("details") or {}
    total_sy = float(details.get("totalSy") or 0)
    pendle_share = None
    if total_supply and total_supply > 0:
        pendle_share = total_sy / total_supply

    return {
        "asset_description_html": info.get("assetDescription"),
        "utilized_protocols": info.get("utilizedProtocols") or [],
        "conversion_rate": conversion,
        "tvl_now": tvl_now,
        "tvl_30d_ago": tvl_30d_ago,
        "tvl_change_30d": tvl_change_30d,
        "tvl_history": hist_df,
        "underlying_market_price_usd": market_price,
        "dex_vs_nav": dex_vs_nav,
        "underlying_total_supply": total_supply,
        "pendle_total_sy": total_sy,
        "pendle_share_of_supply": pendle_share,
        "redemption_buffer_notes": (overlay.redemption_buffer_notes if overlay else None),
    }


def build_incentive(
    snapshot: dict[str, Any],
    *,
    overlay: MarketOverlay | None = None,
) -> dict[str, Any]:
    overlay = overlay or MarketOverlay()
    season_end = None
    if overlay.points_season_end:
        season_end = datetime.fromisoformat(overlay.points_season_end).replace(tzinfo=timezone.utc)

    pendle_mult = None
    for p in snapshot.get("points_raw") or []:
        if p.get("type") == "multiplier" and p.get("pendleAsset") in (None, "basic"):
            pendle_mult = float(p.get("value"))
            break
        if pendle_mult is None and p.get("value") is not None:
            pendle_mult = float(p.get("value"))

    docs_mult = overlay.issuer_points_multiplier_docs
    mult_match = None
    if pendle_mult is not None and docs_mult is not None:
        mult_match = abs(pendle_mult - docs_mult) < 1e-9

    expiry = snapshot.get("expiry")
    season_covers_maturity = None
    if season_end is not None and expiry is not None:
        season_covers_maturity = season_end >= expiry

    return {
        "has_points_programme": snapshot.get("has_points_programme"),
        "points_summary": snapshot.get("points_summary"),
        "pendle_multiplier": pendle_mult,
        "issuer_docs_multiplier": docs_mult,
        "multiplier_matches_docs": mult_match,
        "points_season_end": season_end,
        "season_covers_maturity": season_covers_maturity,
        "maturity": expiry,
    }


def _status(passed: bool | None, review: bool = False) -> str:
    if review or passed is None:
        return "REVIEW"
    return "PASS" if passed else "FAIL"


def _tier_from_statuses(statuses: list[str], *, allow_weak: bool = True) -> str:
    if any(s == "FAIL" for s in statuses):
        return "FAIL"
    if any(s in ("REVIEW", "WEAK") for s in statuses):
        return "WEAK" if allow_weak and any(s == "WEAK" for s in statuses) and not any(
            s == "REVIEW" for s in statuses
        ) else "REVIEW"
    return "PASS"


def _tightest_ok(df: pd.DataFrame) -> dict[str, Any] | None:
    """Smallest-|impact| successful quote, used when nothing clears the 1% cap."""
    if df is None or df.empty or "ok" not in df.columns or "price_impact" not in df.columns:
        return None
    ok = df.loc[df["ok"] == True]  # noqa: E712
    if ok.empty:
        return None
    return ok.loc[ok["price_impact"].abs().idxmin()].to_dict()


def _pick_trade_size(
    locked: pd.DataFrame,
    exit_quotes: pd.DataFrame,
) -> tuple[float | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Largest size with entry impact ≤1% and a working exit quote ≤1% impact."""
    entry_ok = (
        locked.loc[locked["ok"]].copy()
        if (not locked.empty and "ok" in locked.columns and locked["ok"].any())
        else pd.DataFrame()
    )
    exit_ok_df = (
        exit_quotes.loc[exit_quotes["ok"]].copy()
        if (not exit_quotes.empty and "ok" in exit_quotes.columns and exit_quotes["ok"].any())
        else pd.DataFrame()
    )
    if not entry_ok.empty:
        entry_ok = entry_ok.loc[entry_ok["price_impact"].abs() <= PASS_MAX_ENTRY_IMPACT]
    if not exit_ok_df.empty:
        exit_ok_df = exit_ok_df.loc[exit_ok_df["price_impact"].abs() <= PASS_MAX_EXIT_IMPACT]
    if entry_ok.empty:
        return None, None, None
    if exit_ok_df.empty:
        pick = entry_ok.sort_values("size_usd").iloc[-1]
        return float(pick["size_usd"]), pick.to_dict(), None
    common = sorted(set(entry_ok["size_usd"]) & set(exit_ok_df["size_usd"]))
    if not common:
        pick = entry_ok.sort_values("size_usd").iloc[-1]
        return float(pick["size_usd"]), pick.to_dict(), None
    size = float(max(common))
    entry = entry_ok.loc[entry_ok["size_usd"] == size].iloc[0].to_dict()
    exit_row = exit_ok_df.loc[exit_ok_df["size_usd"] == size].iloc[0].to_dict()
    return size, entry, exit_row


def evaluate_checks(
    snapshot: dict[str, Any],
    locked: pd.DataFrame,
    exit_path: dict[str, Any],
    credit: dict[str, Any],
    incentive: dict[str, Any],
    *,
    overlay: MarketOverlay | None = None,
    tbill_apy: float | None = TBILL_APY,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float | None, str, str, str, str]:
    """Two-tier qualification.

    Tier 1 — hard filters (automated PASS/FAIL): gap, tenor, liquidity, track record, yield cap,
    plus premium-after-costs (gap + fixed APY vs T-bills).
    Tier 2 — underwriting (hand + metrics): credit transparency, exit path, concentration,
    points quality, contract risk, pool capacity.
    """
    overlay = overlay or MarketOverlay()
    hard: list[dict[str, Any]] = []
    under: list[dict[str, Any]] = []

    exit_quotes = exit_path.get("exit_quotes")
    if not isinstance(exit_quotes, pd.DataFrame):
        exit_quotes = pd.DataFrame()
    recommended, entry_pick, exit_pick = _pick_trade_size(locked, exit_quotes)

    # ----- Tier 1: hard filters -----
    gap = float(snapshot.get("gap") or 0)
    days = float(snapshot.get("days_to_maturity") or 0)
    liq = float(snapshot.get("pool_liquidity_usd") or 0)
    u_apy = float(snapshot.get("underlying_apy") or 0)

    hard.append(
        {
            "check": "gap",
            "tier": "hard",
            "status": _status(gap >= PASS_MIN_GAP),
            "detail": f"gap={gap*100:.2f}pp (min {PASS_MIN_GAP*100:.0f}pp)",
        }
    )
    tenor_ok = days >= PASS_MIN_DAYS
    hard.append(
        {
            "check": "tenor",
            "tier": "hard",
            "status": _status(tenor_ok),
            "detail": (
                f"days={days:.1f} (min {PASS_MIN_DAYS}"
                f"{'' if days >= PASS_IDEAL_DAYS else f'; ideal {PASS_IDEAL_DAYS}+'})"
            ),
        }
    )
    hard.append(
        {
            "check": "liquidity",
            "tier": "hard",
            "status": _status(liq >= PASS_MIN_LIQUIDITY_USD),
            "detail": f"pool=${liq:,.0f} (min ${PASS_MIN_LIQUIDITY_USD:,.0f})",
        }
    )

    # Track record
    if overlay.past_depegs_or_gated_withdrawals is True:
        hard.append(
            {
                "check": "track_record",
                "tier": "hard",
                "status": "FAIL",
                "detail": "past depeg and/or gated withdrawals flagged in overlay",
            }
        )
    elif overlay.issuer_live_since:
        live_since = datetime.fromisoformat(overlay.issuer_live_since).replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - live_since).total_seconds() / 86400.0
        hard.append(
            {
                "check": "track_record",
                "tier": "hard",
                "status": _status(age_days >= PASS_MIN_ISSUER_TRACK_RECORD_DAYS),
                "detail": (
                    f"issuer_live_since={overlay.issuer_live_since}, age={age_days:.0f}d, "
                    f"min={PASS_MIN_ISSUER_TRACK_RECORD_DAYS}d"
                    + (
                        "; no known depeg/gate"
                        if overlay.past_depegs_or_gated_withdrawals is False
                        else ""
                    )
                ),
            }
        )
    else:
        hard.append(
            {
                "check": "track_record",
                "tier": "hard",
                "status": "REVIEW",
                "detail": "issuer_live_since not set in overlay",
            }
        )

    hard.append(
        {
            "check": "yield_cap",
            "tier": "hard",
            "status": _status(u_apy < PASS_MAX_UNDERLYING_APY),
            "detail": (
                f"underlying_apy={u_apy*100:.2f}% "
                f"(cap <{PASS_MAX_UNDERLYING_APY*100:.0f}%; above = risk signal)"
            ),
        }
    )

    # Prefer cash fill Net APR over convert effectiveApy for the premium gate.
    net_apr = None
    if entry_pick is not None:
        net_apr = entry_pick.get("fixed_apy_formula")
        if net_apr is None:
            net_apr = entry_pick.get("effective_apy")
    if tbill_apy is None:
        best_entry = _tightest_ok(locked)
        if entry_pick is not None and net_apr is not None:
            prem_detail = (
                f"T-bill unavailable; netAPR={float(net_apr)*100:.2f}% "
                f"@ ${recommended:,.0f}; gap={gap*100:.2f}pp"
            )
        elif best_entry is not None:
            best_net = best_entry.get("fixed_apy_formula")
            net_txt = "n/a" if best_net is None else f"{float(best_net)*100:.2f}%"
            prem_detail = (
                f"T-bill unavailable; tightest entry impact="
                f"{abs(float(best_entry['price_impact']))*10_000:.0f} bp "
                f"at ${float(best_entry['size_usd']):,.0f}, netAPR={net_txt}"
            )
        else:
            prem_detail = "T-bill unavailable; no entry quote"
        hard.append(
            {
                "check": "premium_after_costs",
                "tier": "hard",
                "status": "REVIEW",
                "detail": prem_detail,
            }
        )
    else:
        premium_ok = (
            gap >= PASS_MIN_GAP
            and net_apr is not None
            and float(net_apr) > tbill_apy
            and float(net_apr) > 0
        )
        if entry_pick is None:
            best_entry = _tightest_ok(locked)
            if best_entry is None:
                prem_detail = "no entry quote"
            else:
                best_net = best_entry.get("fixed_apy_formula")
                net_txt = "n/a" if best_net is None else f"{float(best_net)*100:.2f}%"
                prem_detail = (
                    f"no size with |entry impact| ≤ {PASS_MAX_ENTRY_IMPACT*100:.0f}%; "
                    f"tightest={abs(float(best_entry['price_impact']))*10_000:.0f} bp "
                    f"at ${float(best_entry['size_usd']):,.0f}, netAPR={net_txt}; "
                    f"gap={gap*100:.2f}pp vs T-bill {tbill_apy*100:.2f}%"
                )
        else:
            prem_detail = (
                f"netAPR={float(net_apr)*100:.2f}% vs T-bill {tbill_apy*100:.2f}% "
                f"@ ${recommended:,.0f}; gap={gap*100:.2f}pp"
            )
        hard.append(
            {
                "check": "premium_after_costs",
                "tier": "hard",
                "status": _status(False if entry_pick is None else premium_ok),
                "detail": prem_detail,
            }
        )

    hard_df = pd.DataFrame(hard)
    hard_tier = "FAIL" if (hard_df["status"] == "FAIL").any() else (
        "REVIEW" if (hard_df["status"] == "REVIEW").any() else "PASS"
    )

    # ----- Tier 2: underwriting -----
    # Credit transparency (hand)
    under.append(
        {
            "check": "credit_transparency",
            "tier": "underwriting",
            "status": (overlay.credit_transparency or "REVIEW").upper(),
            "detail": overlay.credit_transparency_note
            or ("Pendle assetDescription present" if credit.get("asset_description_html") else "no description"),
        }
    )

    # Exit path: combine quotes + hand score
    withdrawal = (exit_path.get("withdrawal_description") or "").strip()
    auto_exit = "REVIEW"
    auto_detail = "no exit quote"
    if exit_pick and exit_pick.get("exit_token") == "USDC":
        auto_exit = "PASS"
        auto_detail = (
            f"Pendle→USDC impact={float(exit_pick['price_impact'])*100:.3f}% "
            f"@ ${recommended:,.0f}; protocol: {withdrawal[:80]}"
        )
    elif exit_pick and exit_pick.get("exit_token") == "underlying":
        auto_exit = "WEAK"
        auto_detail = (
            f"Pendle→underlying only; impact={float(exit_pick['price_impact'])*100:.3f}%; "
            f"protocol: {withdrawal[:80]}"
        )
        if overlay.secondary_exit_notes:
            auto_detail += f" | secondary: {overlay.secondary_exit_notes[:100]}"
    else:
        best_exit = _tightest_ok(exit_quotes)
        if best_exit is not None:
            auto_exit = "WEAK"
            auto_detail = (
                f"no exit inside {PASS_MAX_EXIT_IMPACT*100:.0f}% impact; "
                f"tightest {best_exit.get('exit_token')} impact="
                f"{abs(float(best_exit['price_impact']))*100:.2f}% "
                f"at ${float(best_exit['size_usd']):,.0f}"
            )
            if withdrawal:
                auto_detail += f"; protocol: {withdrawal[:80]}"
        elif not withdrawal:
            auto_exit = "FAIL"
            auto_detail = "missing protocol redemption description and no exit quote"
        else:
            auto_exit = "REVIEW"
            auto_detail = f"no exit quote; protocol: {withdrawal[:80]}"

    hand_exit = (overlay.exit_path_score or "").upper() or None
    exit_status = hand_exit or auto_exit
    exit_detail = overlay.exit_path_note or auto_detail
    under.append(
        {
            "check": "exit_path",
            "tier": "underwriting",
            "status": exit_status,
            "detail": exit_detail,
        }
    )

    # Concentration (auto)
    share = credit.get("pendle_share_of_supply")
    if share is None:
        under.append(
            {
                "check": "concentration",
                "tier": "underwriting",
                "status": "REVIEW",
                "detail": "pendle share of supply n/a",
            }
        )
    elif share > PASS_MAX_PENDLE_SHARE:
        under.append(
            {
                "check": "concentration",
                "tier": "underwriting",
                "status": "FAIL",
                "detail": f"pendle_share={share*100:.1f}% (fail >{PASS_MAX_PENDLE_SHARE*100:.0f}%)",
            }
        )
    elif share > PASS_WARN_PENDLE_SHARE:
        under.append(
            {
                "check": "concentration",
                "tier": "underwriting",
                "status": "WEAK",
                "detail": f"pendle_share={share*100:.1f}% (warn >{PASS_WARN_PENDLE_SHARE*100:.0f}%)",
            }
        )
    else:
        under.append(
            {
                "check": "concentration",
                "tier": "underwriting",
                "status": "PASS",
                "detail": f"pendle_share={share*100:.1f}%",
            }
        )

    # Points quality (hand preferred, else heuristic)
    if overlay.points_quality:
        under.append(
            {
                "check": "points_quality",
                "tier": "underwriting",
                "status": overlay.points_quality.upper(),
                "detail": overlay.points_quality_note
                or (incentive.get("points_summary") or "hand-scored"),
            }
        )
    elif not incentive.get("has_points_programme"):
        under.append(
            {
                "check": "points_quality",
                "tier": "underwriting",
                "status": "PASS",
                "detail": "no points programme — premium must stand on credit alone",
            }
        )
    else:
        status = "REVIEW"
        parts = [incentive.get("points_summary") or "points listed"]
        if incentive.get("season_covers_maturity") is True:
            status = "PASS"
            parts.append("season covers maturity")
        elif incentive.get("season_covers_maturity") is False:
            status = "FAIL"
            parts.append("season ends before maturity")
        else:
            parts.append("season end unset")
        if overlay.points_live_token is True:
            parts.append("live token")
        elif overlay.points_live_token is False:
            parts.append("no live token yet")
            if status == "PASS":
                status = "WEAK"
        under.append(
            {
                "check": "points_quality",
                "tier": "underwriting",
                "status": status,
                "detail": "; ".join(parts),
            }
        )

    # Contract / admin risk (hand)
    under.append(
        {
            "check": "contract_risk",
            "tier": "underwriting",
            "status": (overlay.contract_risk or "REVIEW").upper(),
            "detail": overlay.contract_risk_note or "set audits/timelock/multisig in overlay",
        }
    )

    # Capacity vs pool (informational) and book policy
    if recommended is None or liq <= 0:
        under.append(
            {
                "check": "pool_capacity",
                "tier": "underwriting",
                "status": "REVIEW",
                "detail": "need recommended size and pool liquidity",
            }
        )
    else:
        pool_share = recommended / liq
        status = "PASS"
        detail = f"size=${recommended:,.0f} = {pool_share*100:.1f}% of pool"
        if overlay.book_nav_usd:
            book_share = recommended / float(overlay.book_nav_usd)
            if book_share > PASS_MAX_BOOK_SHARE:
                status = "FAIL"
            detail += (
                f"; {book_share*100:.1f}% of book ${overlay.book_nav_usd:,.0f} "
                f"(max {PASS_MAX_BOOK_SHARE*100:.0f}%)"
            )
        under.append(
            {
                "check": "pool_capacity",
                "tier": "underwriting",
                "status": status,
                "detail": detail,
            }
        )

    under_df = pd.DataFrame(under)
    underwriting_tier = _tier_from_statuses(list(under_df["status"]))

    # Combined + overall qualification
    checks = pd.concat([hard_df, under_df], ignore_index=True)
    if hard_tier == "FAIL" or underwriting_tier == "FAIL":
        overall = "REJECT"
    elif hard_tier == "PASS" and underwriting_tier in ("PASS", "WEAK"):
        overall = "QUALIFY" if underwriting_tier == "PASS" else "QUALIFY_WEAK"
    else:
        overall = "REVIEW"

    key_risk = overlay.key_risk or "see credit / exit notes"
    return checks, hard_df, under_df, recommended, hard_tier, underwriting_tier, overall, key_risk


def underwrite_market(
    chain_id: int,
    market_address: str,
    *,
    overlay: MarketOverlay | None = None,
    markets: list[dict[str, Any]] | None = None,
    sess: requests.Session | None = None,
    tbill_apy: float | None = TBILL_APY,
) -> UnderwriteResult:
    sess = sess or _session()
    overlay = overlay or MarketOverlay()
    market_address = market_address.lower()
    market = get_market(chain_id, market_address, markets=markets, sess=sess)
    snapshot = build_snapshot(market, sess=sess)
    locked = quote_locked_returns(snapshot, sess=sess)
    exit_path = build_exit_path(snapshot, overlay=overlay, sess=sess)
    credit = build_credit(snapshot, market, overlay=overlay, sess=sess)
    incentive = build_incentive(snapshot, overlay=overlay)
    checks, hard_df, under_df, recommended, hard_tier, under_tier, overall, key_risk = (
        evaluate_checks(
            snapshot,
            locked,
            exit_path,
            credit,
            incentive,
            overlay=overlay,
            tbill_apy=tbill_apy,
        )
    )
    return UnderwriteResult(
        chain_id=chain_id,
        market_address=market_address,
        name=str(snapshot.get("name")),
        protocol=snapshot.get("protocol"),
        snapshot=snapshot,
        locked_return=locked,
        exit_path=exit_path,
        credit=credit,
        incentive=incentive,
        checks=checks,
        hard_filters=hard_df,
        underwriting_checks=under_df,
        recommended_size_usd=recommended,
        key_risk=key_risk,
        hard_tier=hard_tier,
        underwriting_tier=under_tier,
        overall=overall,
    )


def verdict_table(results: list[UnderwriteResult]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for r in results:
        hard_map = {row["check"]: row["status"] for _, row in r.hard_filters.iterrows()}
        under_map = {
            row["check"]: row["status"] for _, row in r.underwriting_checks.iterrows()
        }
        rows.append(
            {
                "market": r.name,
                "protocol": r.protocol,
                "chain": r.snapshot.get("chain"),
                "overall": r.overall,
                "hard_tier": r.hard_tier,
                "underwriting_tier": r.underwriting_tier,
                "gap": hard_map.get("gap"),
                "tenor": hard_map.get("tenor"),
                "liquidity": hard_map.get("liquidity"),
                "track_record": hard_map.get("track_record"),
                "yield_cap": hard_map.get("yield_cap"),
                "premium_after_costs": hard_map.get("premium_after_costs"),
                "credit_transparency": under_map.get("credit_transparency"),
                "exit_path": under_map.get("exit_path"),
                "concentration": under_map.get("concentration"),
                "points_quality": under_map.get("points_quality"),
                "contract_risk": under_map.get("contract_risk"),
                "pool_capacity": under_map.get("pool_capacity"),
                "recommended_size_usd": r.recommended_size_usd,
                "gap_pct": (r.snapshot.get("gap") or 0) * 100,
                "underlying_apy_pct": (r.snapshot.get("underlying_apy") or 0) * 100,
                "days_to_maturity": r.snapshot.get("days_to_maturity"),
                "key_risk": r.key_risk,
            }
        )
    return pd.DataFrame(rows)


def hard_filters_matrix(results: list[UnderwriteResult]) -> pd.DataFrame:
    """Side-by-side hard filters for the PDF / pitch."""
    checks = ["gap", "tenor", "liquidity", "track_record", "yield_cap", "premium_after_costs"]
    data: dict[str, list[Any]] = {"check": checks}
    for r in results:
        m = {row["check"]: row["status"] for _, row in r.hard_filters.iterrows()}
        data[r.name] = [m.get(c) for c in checks]
    return pd.DataFrame(data)


def underwriting_matrix(results: list[UnderwriteResult]) -> pd.DataFrame:
    checks = [
        "credit_transparency",
        "exit_path",
        "concentration",
        "points_quality",
        "contract_risk",
        "pool_capacity",
    ]
    data: dict[str, list[Any]] = {"check": checks}
    for r in results:
        m = {row["check"]: row["status"] for _, row in r.underwriting_checks.iterrows()}
        data[r.name] = [m.get(c) for c in checks]
    return pd.DataFrame(data)
