# ============================================================
# TEMP: dump schema + sample for external review
# ============================================================
import json
import pandas as df

schema_info = {
    "columns": df.columns.tolist(),
    "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    "shape": list(df.shape),
}

with open("schema_dump.json", "w") as f:
    json.dump(schema_info, f, indent=2, default=str)

df.head(20).to_csv("sample_rows.csv", index=False)

print("\nSchema dumped to schema_dump.json")
print("Sample rows dumped to sample_rows.csv")