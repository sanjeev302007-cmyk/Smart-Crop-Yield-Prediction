
import pandas as pd
import os

baseline_path = "outputs/baseline_metrics.csv"
dnn_path = "outputs/dnn_metrics.csv"

print("BASELINE MODEL METRICS")
if os.path.exists(baseline_path):
    baseline = pd.read_csv(baseline_path)
    print(baseline.to_string(index=False))
else:
    print("baseline_metrics.csv not found!")

print("\nDNN MODEL METRICS")
if os.path.exists(dnn_path):
    dnn = pd.read_csv(dnn_path)
    print(dnn.to_string(index=False))
else:
    print("dnn_metrics.csv not found!")
