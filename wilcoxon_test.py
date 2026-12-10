import glob
import os
import warnings
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")


def resolve_csv(base_name: str) -> str:
    exact = f"{base_name}.csv"
    if os.path.exists(exact):
        return exact
    matches = sorted(glob.glob(f"{base_name}_*.csv"))
    if matches:
        return matches[-1]
    raise FileNotFoundError(f"Could not find {exact} or {base_name}_*.csv")

if __name__ == '__main__':
    df_2d = pd.read_csv(resolve_csv("benchmark_2D_results_v2"))
    df_3d = pd.read_csv(resolve_csv("benchmark_3D_results_v2"))

    df_all = pd.concat([
        df_2d.assign(Dim="2D"),
        df_3d.assign(Dim="3D"),
    ], ignore_index=True)

    metrics = [
        ("Success Rate (%)", "higher_is_better"),
        ("Avg Collision Checks", "lower_is_better"),
        ("Avg Time (ms)", "lower_is_better"),
    ]
    baselines = ["Uniform", "Gaussian", "Obstacle", "CVAE"]

    scopes = [
        ("All (2D + 3D)", df_all),
        ("2D Only", df_all[df_all["Dim"] == "2D"]),
        ("3D Only", df_all[df_all["Dim"] == "3D"]),
    ]

    rows = []
    for scope_name, sub_df in scopes:
        for metric, direction in metrics:
            piv = sub_df.pivot(index=["Dim", "Map", "Width"], columns="Sampler", values=metric)
            bridge_vals = piv["Bridge"]

            for other in baselines:
                other_vals = piv[other]
                diff = bridge_vals - other_vals

                if direction == "higher_is_better":
                    wins = int((diff > 0).sum())
                    losses = int((diff < 0).sum())
                else:
                    wins = int((diff < 0).sum())
                    losses = int((diff > 0).sum())
                ties = int((diff == 0).sum())

                stat, p_val = wilcoxon(bridge_vals, other_vals, alternative="two-sided")

                rows.append({
                    "Scope": scope_name,
                    "Metric": metric,
                    "Comparison": f"Bridge vs. {other}",
                    "Total Pairs (N)": len(piv),
                    "Non-Zero Pairs (n)": len(piv) - ties,
                    "Bridge Wins": wins,
                    "Ties": ties,
                    "Bridge Losses": losses,
                    "Wilcoxon W": round(float(stat), 4),
                    "p-value": float(p_val),
                    "Significant (p < 0.05)": "Yes" if p_val < 0.05 else "No",
                })

    res_df = pd.DataFrame(rows)
    res_df.to_csv("wilcoxon_test_results.csv", index=False)
    print("Saved wilcoxon_test_results.csv successfully.")