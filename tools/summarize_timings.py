#!/usr/bin/env python3
"""
Summarize timings and sustained load test from on-device CarDD detector runs.
Usage:
    python tools/summarize_timings.py --timings runs/run_xxx/timings.csv [--sustained runs/run_xxx/sustained.csv] [--plot output.png]
"""

import argparse
import sys
import os

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Error: pandas and numpy are required. Install with: pip install pandas numpy")
    sys.exit(1)


def summarize_timings(timings_csv: str):
    if not os.path.isfile(timings_csv):
        print(f"Error: {timings_csv} does not exist")
        return

    df = pd.read_csv(timings_csv)
    df["pipeline_ms"] = df["preprocess_ms"] + df["inference_ms"] + df["postprocess_ms"]
    print(f"\n========================================================")
    print(f"TIMINGS SUMMARY: {timings_csv}")
    print(f"Total rows: {len(df)}")
    print(f"========================================================\n")

    # 1. Cold start rows
    cold_df = df[df["phase"] == "cold"]
    if not cold_df.empty:
        print("--- COLD START ROWS (FIRST INFERENCE PER THREAD) ---")
        for _, row in cold_df.iterrows():
            print(f"  Threads: {row['threads']} | Image: {row['image_id']} | Total: {row['total_ms']:.2f} ms "
                  f"(Decode: {row['decode_ms']:.2f}ms, Prep: {row['preprocess_ms']:.2f}ms, "
                  f"Infer: {row['inference_ms']:.2f}ms, Post: {row['postprocess_ms']:.2f}ms)")
        print()

    # 2. Warmup rows count
    warmup_df = df[df["phase"] == "warmup"]
    if not warmup_df.empty:
        print(f"Warmup rows recorded: {len(warmup_df)} (excluded from benchmark stats)\n")

    # 3. Measured benchmark rows
    measure_df = df[df["phase"] == "measure"]
    if measure_df.empty:
        print("No 'measure' phase rows found.")
        return

    stages = ["decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "pipeline_ms", "total_ms"]
    threads_list = sorted(measure_df["threads"].unique())

    for th in threads_list:
        sub = measure_df[measure_df["threads"] == th]
        print(f"--------------------------------------------------------")
        print(f"THREADS: {th}  (Samples: {len(sub)})")
        print(f"--------------------------------------------------------")
        header = f"{'Stage':<16} | {'Mean':<8} | {'Std':<8} | {'Min':<8} | {'Median':<8} | {'P95':<8} | {'Max':<8}"
        print(header)
        print("-" * len(header))

        for stage in stages:
            vals = sub[stage].values
            mean_v = np.mean(vals)
            std_v = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            min_v = np.min(vals)
            median_v = np.median(vals)
            p95_v = np.percentile(vals, 95, method="lower")
            max_v = np.max(vals)

            print(f"{stage:<16} | {mean_v:<8.2f} | {std_v:<8.2f} | {min_v:<8.2f} | {median_v:<8.2f} | {p95_v:<8.2f} | {max_v:<8.2f}")
        print()


def summarize_sustained(sustained_csv: str, plot_file: str = None):
    if not os.path.isfile(sustained_csv):
        return

    df = pd.read_csv(sustained_csv)
    print(f"\n========================================================")
    print(f"SUSTAINED LOAD SUMMARY: {sustained_csv}")
    print(f"Total check intervals: {len(df)}")
    print(f"========================================================\n")

    if df.empty:
        print("Sustained CSV is empty.")
        return

    start_temp = df["battery_temp_c"].iloc[0]
    end_temp = df["battery_temp_c"].iloc[-1]
    max_temp = df["battery_temp_c"].max()

    start_lat = df["median_latency_ms_last10"].iloc[0]
    end_lat = df["median_latency_ms_last10"].iloc[-1]
    max_lat = df["median_latency_ms_last10"].max()

    print(f"Elapsed Time:      {df['elapsed_s'].iloc[-1]:.1f} s")
    print(f"Total Iterations:  {df['iter'].iloc[-1]}")
    print(f"Battery Temp (°C): Start={start_temp:.1f}, End={end_temp:.1f}, Peak={max_temp:.1f}")
    print(f"Latency (ms):      Start={start_lat:.1f}, End={end_lat:.1f}, Peak={max_lat:.1f}")
    if "thermal_status" in df.columns:
        print(f"Thermal Statuses:  {df['thermal_status'].unique().tolist()}")
    if "pss_mb" in df.columns:
        print(f"Process PSS (MB):  Start={df['pss_mb'].iloc[0]:.1f}, End={df['pss_mb'].iloc[-1]:.1f}, Peak={df['pss_mb'].max():.1f}")
    print()

    if plot_file:
        try:
            import matplotlib.pyplot as plt
            fig, ax1 = plt.subplots(figsize=(10, 5))

            color = 'tab:blue'
            ax1.set_xlabel('Elapsed Time (s)')
            ax1.set_ylabel('Median Latency (ms)', color=color)
            ax1.plot(df['elapsed_s'], df['median_latency_ms_last10'], color=color, marker='o', label='Latency (ms)')
            ax1.tick_params(axis='y', labelcolor=color)

            ax2 = ax1.twinx()
            color = 'tab:red'
            ax2.set_ylabel('Battery Temp (°C)', color=color)
            ax2.plot(df['elapsed_s'], df['battery_temp_c'], color=color, linestyle='--', marker='s', label='Temp (°C)')
            ax2.tick_params(axis='y', labelcolor=color)

            plt.title('Sustained Load: Latency vs Battery Temperature')
            fig.tight_layout()
            plt.savefig(plot_file, dpi=150)
            print(f"Saved plot to: {plot_file}")
        except ImportError:
            print("Note: matplotlib not installed; skipping plot generation.")


def main():
    parser = argparse.ArgumentParser(description="Summarize CarDD Android benchmark results")
    parser.add_argument("--timings", required=True, help="Path to timings.csv")
    parser.add_argument("--sustained", default=None, help="Path to sustained.csv")
    parser.add_argument("--plot", default=None, help="Optional output PNG path for sustained latency vs temp plot")

    args = parser.parse_args()
    summarize_timings(args.timings)
    if args.sustained:
        summarize_sustained(args.sustained, args.plot)


if __name__ == "__main__":
    main()
