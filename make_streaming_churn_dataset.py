"""Generate the synthetic 'Person X' music-streaming churn dataset used in the workshop.

One row = one subscriber in one monthly snapshot (Jan-Aug 2025).
Targets: `churned` = cancels within 30 days after the snapshot (classification);
`listen_hours_next_30d` = hours listened in the next month, blank if they left or no next month exists (regression).

Planted teaching traps:
  * ~1.2% exact duplicate rows (double-write in ingestion)
  * listen_hours_30d logged in SECONDS for web users Jan-Mar (logger bug, fixed in April)
  * ~8% missing age (more for smart-speaker sign-ups), some missing skips
  * account_status: filled in at data-pull time -> target leakage
  * Jul-Aug: a rival launches a free tier -> long-tenure users churn more (concept drift)
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
MONTHS = pd.period_range("2025-01", "2025-08", freq="M")
CITIES = ["Colombo", "Kandy", "Galle", "Jaffna", "Kurunegala", "Negombo", "Other"]
CITY_P = [0.38, 0.13, 0.09, 0.08, 0.07, 0.07, 0.18]
PLANS = ["Basic", "Pro", "Family", "Student"]
PLAN_P = [0.45, 0.25, 0.15, 0.15]
DEVICES = ["mobile", "web", "desktop", "smart_speaker"]
DEV_P = [0.58, 0.18, 0.14, 0.10]


def new_subscribers(n, start_id, month_idx):
    plan = rng.choice(PLANS, n, p=PLAN_P)
    age = np.where(plan == "Student", rng.normal(21, 2.2, n), rng.normal(33, 10, n))
    age = np.clip(age, 16, 72).round()
    return pd.DataFrame({
        "subscriber_id": np.arange(start_id, start_id + n),
        "age": age,
        "city": rng.choice(CITIES, n, p=CITY_P),
        "plan": plan,
        "device": rng.choice(DEVICES, n, p=DEV_P),
        # existing base has some history; new joiners start at 0
        "tenure_months": (rng.gamma(2.0, 9.0, n).round() if month_idx < 0 else np.zeros(n)),
        "engagement": rng.normal(0.25, 1.0, n),
        "decay": rng.choice([0.0, -0.25], n, p=[0.8, 0.2]),  # some users quietly fade
        "prev_hours": np.nan,
        "discount_used": rng.random(n) < 0.18,
    })


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


active = new_subscribers(6000, 100000, -1)
next_id = 100000 + 6000
rows = []

for mi, month in enumerate(MONTHS):
    joiners = new_subscribers(int(rng.normal(650, 40)), next_id, mi)
    next_id += len(joiners)
    active = pd.concat([active, joiners], ignore_index=True)
    n = len(active)

    # evolve engagement
    active["engagement"] = (0.82 * active["engagement"] + active["decay"]
                            + rng.normal(0.05, 0.45, n))
    e = active["engagement"].to_numpy()

    hours = np.exp(2.7 + 0.55 * e + rng.normal(0, 0.35, n))
    hours = np.clip(hours, 0, 300)
    days_since = np.clip(np.round(np.exp(1.75 - 1.0 * e + rng.normal(0, 0.55, n))) - 1, 0, 30)
    trend = np.where(active["prev_hours"].isna(), 0.0,
                     (hours - active["prev_hours"]) / (active["prev_hours"] + 1))
    trend = np.clip(trend, -1, 3)
    skips = np.clip(rng.normal(3.5 - 0.6 * e, 1.2, n), 0, None).round(1)
    playlists = rng.poisson(np.clip(1.2 + 0.7 * e, 0.05, None))
    plan = active["plan"].to_numpy()
    tickets = rng.poisson(np.where(plan == "Basic", 0.35, 0.22) + 0.15 * (e < -1))
    pay_fail = rng.poisson(np.where(plan == "Basic", 0.18, np.where(plan == "Student", 0.22, 0.07)))
    tenure = active["tenure_months"].to_numpy()
    age = active["age"].to_numpy()

    # ---- true churn mechanism ----
    z = (-4.05
         + 0.075 * days_since
         - 0.45 * e
         - 0.55 * np.clip(trend, -1, 1)
         + 0.55 * pay_fail
         + 0.30 * tickets
         + 0.10 * (skips - 3.5)
         - 0.022 * np.minimum(tenure, 36)
         + 0.55 * (tenure <= 2)                      # brand-new users are fragile
         + np.select([plan == "Pro", plan == "Family", plan == "Student"], [-0.35, -0.60, 0.25], 0.0)
         + 0.012 * (age - 32) ** 2 / 10 - 0.25       # U-shaped age effect
         - 0.35 * active["discount_used"].to_numpy()
         + 0.40 * ((plan == "Basic") & (hours < 6))  # interaction
         + 0.90 * ((days_since >= 12) & (days_since < 25))   # threshold: the 'gone quiet' zone
         + 0.80 * (pay_fail >= 2)                            # involuntary churn kicks in
         + 1.00 * ((plan == "Student") & (age >= 24))        # graduated students lose the discount
         - 0.60 * ((playlists >= 3) & (tenure >= 12))        # invested, loyal users
         )
    if month >= pd.Period("2025-07", "M"):
        # rival free tier: loyal, long-tenure users start switching (concept drift)
        z = z + 0.45 * (tenure >= 18) + 0.10
    churn = rng.random(n) < sigmoid(z)

    snap = pd.DataFrame({
        "subscriber_id": active["subscriber_id"],
        "snapshot_month": str(month),
        "age": age,
        "city": active["city"],
        "plan": plan,
        "device": active["device"],
        "tenure_months": tenure.astype(int),
        "listen_hours_30d": hours.round(2),
        "days_since_last_listen": days_since.astype(int),
        "listening_trend": trend.round(3),
        "skips_per_session": skips,
        "playlists_created_30d": playlists,
        "support_tickets_90d": tickets,
        "payment_failures_90d": pay_fail,
        "discount_used": active["discount_used"].astype(int),
        "churned": churn.astype(int),
    })
    rows.append(snap)

    # carry state forward; churners leave
    active["prev_hours"] = hours
    active["tenure_months"] = active["tenure_months"] + 1
    active = active.loc[~churn].reset_index(drop=True)

df = pd.concat(rows, ignore_index=True)

# regression target: hours listened in the NEXT 30 days (only for subscribers who stayed and have a next snapshot)
nxt = df[["subscriber_id", "snapshot_month", "listen_hours_30d"]].copy()
nxt["snapshot_month"] = (pd.PeriodIndex(nxt["snapshot_month"], freq="M") - 1).astype(str)
nxt = nxt.rename(columns={"listen_hours_30d": "listen_hours_next_30d"})
df = df.merge(nxt, on=["subscriber_id", "snapshot_month"], how="left")

# ---- plant the traps ----
# 1. web logger recorded seconds instead of hours Jan-Mar
bug = (df["device"] == "web") & (df["snapshot_month"] <= "2025-03")
df.loc[bug, "listen_hours_30d"] = (df.loc[bug, "listen_hours_30d"] * 3600).round(0)

# 2. missing values
miss_age = rng.random(len(df)) < np.where(df["device"] == "smart_speaker", 0.22, 0.06)
df.loc[miss_age, "age"] = np.nan
df.loc[rng.random(len(df)) < 0.03, "skips_per_session"] = np.nan

# 3. leakage: status pulled AFTER the outcome was known
status = np.where(df["churned"] == 1, "cancelled", "active")
paused = (df["churned"] == 0) & (rng.random(len(df)) < 0.02)
status = np.where(paused, "paused", status)
flip = (df["churned"] == 1) & (rng.random(len(df)) < 0.03)   # a few not yet processed
status = np.where(flip, "active", status)
df["account_status"] = status

# 4. duplicates
dups = df.sample(frac=0.012, random_state=7)
df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True)

cols = ["subscriber_id", "snapshot_month", "age", "city", "plan", "device", "tenure_months",
        "listen_hours_30d", "days_since_last_listen", "listening_trend", "skips_per_session",
        "playlists_created_30d", "support_tickets_90d", "payment_failures_90d",
        "discount_used", "account_status", "listen_hours_next_30d", "churned"]
df = df[cols]
df.to_csv("streaming_churn.csv", index=False)
print(df.shape)
print(df.groupby("snapshot_month")["churned"].agg(["size", "mean"]).round(4))
