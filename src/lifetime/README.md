# OrbitScreen updated intermediate model v2

Run from the OrbitScreen project root:

```powershell
python scripts\05_engineer_physics_features_v2.py
python scripts\06_train_intermediate_model_v2.py
```

This version adds orbital-state and observed-change features and uses a NORAD-ID
holdout so the same object is not deliberately placed in both train and test.

It records the previous baseline:
MAE 2062.99 days, RMSE 3495.17 days, R2 0.3438.

The new metrics are written to:
models\intermediate_physics_ml_v2_metrics.json

Note: the history features are a first intermediate implementation. For the
final model, process TLE history with cross-year state so 7/30/90-day trends
are truly available across year/chunk boundaries, and add a validated
thermospheric density model plus ballistic coefficient.
