"""
EDA — Orbital Decay Dataset
Run this to reproduce every chart and stat referenced in the summary.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

df = pd.read_csv("orbital_decay_dataset.csv", parse_dates=["launch_date", "decay_date"])

print("=" * 60)
print("BASIC SHAPE & MISSINGNESS")
print("=" * 60)
print(df.shape)
print(df.isna().sum())
print()

print("=" * 60)
print("TARGET VARIABLE: days_in_orbit")
print("=" * 60)
print(df["days_in_orbit"].describe())
print(f"Skewness: {df['days_in_orbit'].skew():.2f}")
print()

# ------------------------------------------------------------
# 1. Target distribution — raw vs log-transformed
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df["days_in_orbit"], bins=80, color="#2C3E50")
axes[0].set_title("days_in_orbit — raw distribution")
axes[0].set_xlabel("Days in orbit")
axes[0].set_ylabel("Count")

axes[1].hist(np.log10(df["days_in_orbit"]), bins=80, color="#2C3E50")
axes[1].set_title("log10(days_in_orbit) — log-transformed")
axes[1].set_xlabel("log10(Days in orbit)")
plt.tight_layout()
plt.savefig("eda_01_target_distribution.png")
plt.close()

# ------------------------------------------------------------
# 2. Target by object_type
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
order = df.groupby("object_type")["days_in_orbit"].median().sort_values().index
df.boxplot(column="days_in_orbit", by="object_type", ax=ax,
           positions=range(len(order)), grid=False)
ax.set_yscale("log")
ax.set_title("days_in_orbit by object_type (log scale)")
ax.set_xlabel("object_type")
ax.set_ylabel("Days in orbit (log scale)")
plt.suptitle("")
plt.tight_layout()
plt.savefig("eda_02_by_object_type.png")
plt.close()

print("Median days_in_orbit by object_type:")
print(df.groupby("object_type")["days_in_orbit"].median().sort_values())
print()

# ------------------------------------------------------------
# 3. Perigee vs days_in_orbit (the physically expected relationship)
# ------------------------------------------------------------
leo = df[df["is_leo"]]
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(leo["perigee_km"], leo["days_in_orbit"], s=4, alpha=0.25, color="#2C3E50")
ax.set_yscale("log")
ax.set_xlabel("Perigee (km)")
ax.set_ylabel("Days in orbit (log scale)")
ax.set_title("Perigee vs days_in_orbit (LEO objects only)")
plt.tight_layout()
plt.savefig("eda_03_perigee_vs_decay.png")
plt.close()

corr = leo[["perigee_km", "apogee_km", "inclination_deg", "period_min", "days_in_orbit"]].corr()
print("Correlation matrix (LEO subset, days_in_orbit vs features):")
print(corr["days_in_orbit"].sort_values())
print()

# ------------------------------------------------------------
# 4. Launches and decays over time
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.5))
df["launch_year"] = df["launch_date"].dt.year
yearly = df.groupby("launch_year").size()
ax.bar(yearly.index, yearly.values, color="#2C3E50")
ax.set_title("Decayed objects by launch year")
ax.set_xlabel("Launch year")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("eda_04_launches_by_year.png")
plt.close()

# ------------------------------------------------------------
# 5. RCS missingness check — does it differ systematically by type?
# ------------------------------------------------------------
print("=" * 60)
print("RCS MISSINGNESS BY OBJECT TYPE")
print("=" * 60)
rcs_by_type = df.groupby("object_type")["has_rcs"].mean()
print(rcs_by_type)
print()

fig, ax = plt.subplots(figsize=(6, 4))
rcs_by_type.plot(kind="bar", ax=ax, color="#2C3E50")
ax.set_title("Fraction of rows with RCS data, by object_type")
ax.set_ylabel("Fraction with RCS present")
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("eda_05_rcs_missingness.png")
plt.close()

# ------------------------------------------------------------
# 6. is_leo vs non-LEO split
# ------------------------------------------------------------
print("=" * 60)
print("LEO vs NON-LEO")
print("=" * 60)
print(df["is_leo"].value_counts())
print(df.groupby("is_leo")["days_in_orbit"].median())

print()
print("Saved 5 charts: eda_01 through eda_05 .png")
