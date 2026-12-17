import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "KF_results.csv"


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Kalman Fusion Results", fontsize=14, fontweight="bold")

    # 1. 2D Trajectory (Easting - Northing)
    ax = axes[0, 0]
    ax.plot(df["E_real"], df["N_real"], label="Ground Truth (Real)", color="black", linewidth=2)
    ax.plot(df["E_imu"], df["N_imu"], label="IMU Only (DR)", color="tab:orange", linestyle="--", alpha=0.85)
    ax.plot(df["E_fuz"], df["N_fuz"], label="Fusion (KF)", color="tab:blue", linewidth=1.8)

    avl_valid = df.dropna(subset=["E_avl", "N_avl"])
    if not avl_valid.empty:
        ax.scatter(
            avl_valid["E_avl"],
            avl_valid["N_avl"],
            s=14,
            color="tab:green",
            alpha=0.55,
            label="AVL Measurements",
        )

    rej = df[df["state"] == "rejected"].dropna(subset=["E_avl", "N_avl"])
    if not rej.empty:
        ax.scatter(
            rej["E_avl"],
            rej["N_avl"],
            s=26,
            facecolors="none",
            edgecolors="tab:red",
            linewidths=1.2,
            label="Rejected AVL (Gating)",
        )

    ax.set_title("2D Trajectory Comparison")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.axis("equal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

    # 2. Horizontal Position Error Over Time
    ax = axes[0, 1]
    t = df["t"]
    ax.plot(t, df["err_imu"], label="IMU Error (m)", color="tab:orange", alpha=0.85)
    ax.plot(t, df["err_avl"], ".", markersize=3, label="AVL Error (m)", color="tab:green", alpha=0.65)
    ax.plot(t, df["err_fuz"], label="Fusion Error (m)", color="tab:blue", linewidth=1.6)
    ax.set_title("Horizontal Position Error Over Time")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Error (m)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

    # 3. Fusion Error vs. Filter Uncertainty (1-sigma)
    ax = axes[1, 0]
    ax.plot(t, df["err_fuz"], label="Actual Fusion Error (m)", color="tab:blue", linewidth=1.5)
    if "sigma_pos" in df.columns:
        ax.plot(t, df["sigma_pos"], label="KF Position Sigma (m)", color="tab:purple", linestyle="--", linewidth=1.4)
    ax.set_title("Fusion Error vs. Filter Uncertainty")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Meters (m)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

    # 4. Measurement Gating States 
    ax = axes[1, 1]
    upd = df[df["state"] == "measurement"]
    rej_t = df[df["state"] == "only_prediction"]
    ax.eventplot(
        [upd["t"].values],
        lineoffsets=1.0,
        linelengths=0.4,
        colors="tab:green",
        label=f"Measurement ({len(upd)})",
    )
    if len(rej_t) > 0:
        ax.eventplot(
            [rej_t["t"].values],
            lineoffsets=0.0,
            linelengths=0.4,
            colors="tab:red",
            label=f"Only Prediction ({len(rej_t)})",
        )
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["Rejected", "Update"])
    ax.set_ylim(-0.7, 1.7)
    ax.set_xlabel("Time t (s)")
    ax.set_title("Chi-Square Gating Decisions")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    out_img = csv_path.with_suffix(".png")
    plt.savefig(out_img, dpi=150)
    print(f"Plot saved to: {out_img}")
    plt.show()


if __name__ == "__main__":
    main()