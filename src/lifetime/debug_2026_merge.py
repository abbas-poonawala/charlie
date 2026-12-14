import os
import glob

tle_dir = 'data/raw/hf_tle/'
print(f"Directory exists: {os.path.exists(tle_dir)}")
print(f"Directory contents: {os.listdir(tle_dir) if os.path.exists(tle_dir) else 'N/A'}")

# Try different patterns
for pattern in ['tle_*.parquet', '*tle*.parquet', '*.parquet']:
    files = glob.glob(os.path.join(tle_dir, pattern))
    print(f"Pattern '{pattern}': {len(files)} files")