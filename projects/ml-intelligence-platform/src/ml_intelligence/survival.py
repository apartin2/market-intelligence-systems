from __future__ import annotations

import pandas as pd


def kaplan_meier_curve(durations: pd.Series | list[float], observed: pd.Series | list[int]) -> pd.DataFrame:
    """Exact Kaplan-Meier product-limit estimator for right-censored durations."""
    df = pd.DataFrame({"time": list(durations), "event": list(observed)})
    if df.empty:
        return pd.DataFrame(columns=["time", "at_risk", "events", "censored", "survival"])
    if (df["time"] < 0).any():
        raise ValueError("Durations must be non-negative")

    summary = (
        df.groupby("time", as_index=False)
        .agg(total=("event", "size"), events=("event", "sum"))
        .sort_values("time")
        .reset_index(drop=True)
    )
    summary["censored"] = summary["total"] - summary["events"]

    n_at_risk = len(df)
    survival = 1.0
    rows = []
    for row in summary.itertuples(index=False):
        if row.events > 0 and n_at_risk > 0:
            survival *= 1.0 - (row.events / n_at_risk)
        rows.append(
            {
                "time": float(row.time),
                "at_risk": int(n_at_risk),
                "events": int(row.events),
                "censored": int(row.censored),
                "survival": round(float(survival), 6),
            }
        )
        n_at_risk -= int(row.total)
    return pd.DataFrame(rows)


def empirical_lapse_horizon(curve: pd.DataFrame, target_survival: float = 0.25) -> float | None:
    """Return the earliest duration where survival drops to or below ``target_survival``."""
    if curve.empty:
        return None
    crossed = curve.loc[curve["survival"] <= target_survival, "time"]
    return float(crossed.iloc[0]) if not crossed.empty else None


def build_interpurchase_durations(transactions: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Compute completed (observed=1) and open right-censored (observed=0) gaps before ``as_of``."""
    cutoff = pd.Timestamp(as_of)
    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    orders = (
        frame.loc[frame["timestamp"] < cutoff, ["customer_id", "transaction_id", "timestamp"]]
        .groupby(["customer_id", "transaction_id"], as_index=False)["timestamp"]
        .max()
        .sort_values(["customer_id", "timestamp"])
    )
    if orders.empty:
        raise ValueError("No transactions exist before as_of")

    rows: list[dict] = []
    for customer_id, grp in orders.groupby("customer_id"):
        times = grp["timestamp"].tolist()
        for prev, curr in zip(times, times[1:], strict=False):
            rows.append({"customer_id": customer_id, "duration_days": (curr - prev).days, "observed": 1})
        rows.append({"customer_id": customer_id, "duration_days": (cutoff - times[-1]).days, "observed": 0})
    return pd.DataFrame(rows)
