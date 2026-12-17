import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent        # ...\Bitirme\KalmanFilter
PROJECT_DIR = BASE_DIR.parent                   # ...\Bitirme

# Data file locations
IMU_CSV = PROJECT_DIR / "Data" / "imu_sim_lci1.csv"
AVL_CSV = PROJECT_DIR / "Data" / "results_sp_lg.csv"
OUT_CSV = BASE_DIR / "KF_results.csv"

SIGMA_A    = 0.05     # ivme girdisinin beyaz gürültüsü (m/s²)
SIGMA_B_RW = 0.002    # bias rastgele yürüyüşü (m/s² /√s)
SIGMA_Z    = 8.0      # sarı nokta ölçüm hatası (m, 1σ)
KAPI       = 13.8     # kapı testi eşiği (χ², 2 serbestlik, %99,9)
P0_POS, P0_VEL, P0_BIAS = 1.0, 0.1, 0.02

T_ENU_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])

def R_euler(roll, pitch, yaw):
    return T_ENU_NED @ Rot.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()


def main():
    imu_csv = sys.argv[1] if len(sys.argv) > 1 else IMU_CSV
    avl_csv = sys.argv[2] if len(sys.argv) > 2 else AVL_CSV
    out_csv = sys.argv[3] if len(sys.argv) > 3 else OUT_CSV

    d = pd.read_csv(imu_csv)
    T = float(np.median(np.diff(d.t)))
    n = len(d)
    f = d[["ax", "ay", "az"]].values # imu data
    w = d[["gx", "gy", "gz"]].values # gyro data

    avl = pd.read_csv(avl_csv)
    avl = avl[avl.status == "SUCCESS"][["name", "pred_easting", "pred_northing"]]
    avl = d[["name"]].merge(avl, on="name", how="left")
    z_all = avl[["pred_easting", "pred_northing"]].values
    has_z = ~np.isnan(z_all[:, 0])

    R = R_euler(d.roll[0], d.pitch[0], d.yaw[0])
    a_h = np.zeros((n, 2))
    for k in range(n):
        a_h[k] = (R @ f[k])[:2]
        R = R @ Rot.from_rotvec(w[k] * T).as_matrix()

    # System Model
    F = np.array([[1, 0, T, 0],
              [0, 1, 0, T],
              [0, 0, 1, 0],
              [0, 0, 0, 1]], dtype=float)

    B = np.array([[0.5 * T**2, 0],
                [0, 0.5 * T**2],
                [T, 0],
                [0, T]], dtype=float)
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1

    # Noise covariance matrices
    G = np.zeros((4, 2))
    G[0, 0] = G[1, 1] = 0.5 * T**2
    G[2, 0] = G[3, 1] = T
    Q = G @ G.T * SIGMA_A**2
    Rz = np.eye(2) * SIGMA_Z**2
    P = np.diag([P0_POS**2] * 2 + [P0_VEL**2] * 2)

    x = np.array([d.E[0], d.N[0], d.vE[0], d.vN[0]]) # initial state

    # sadece IMU (ölü hesap) karşılaştırması için
    x_dr = x[:4].copy()

    data_log = []
    n_kabul = n_red = 0
    for k in range(n):
        state = "only_prediction"
        if has_z[k]:  # if AVL measurement is available
            nu = z_all[k] - H @ x
            S = H @ P @ H.T + Rz
            d2 = float(nu @ np.linalg.solve(S, nu))
            if d2 <= KAPI:
                K = P @ H.T @ np.linalg.inv(S)
                x = x + K @ nu
                P = (np.eye(4) - K @ H) @ P
                state, n_kabul = "measurement", n_kabul + 1
            else:
                state, n_red = "only_prediction", n_red + 1

        data_log.append([d.name[k], d.t[k], x[0], x[1], x[2], x[3],
                      x_dr[0], x_dr[1], np.sqrt(P[0, 0] + P[1, 1]), state])
        # prediction
        x = F @ x + B @ a_h[k]
        P = F @ P @ F.T + Q
        x_dr = np.array([x_dr[0] + x_dr[2] * T + 0.5 * a_h[k, 0] * T**2,
                         x_dr[1] + x_dr[3] * T + 0.5 * a_h[k, 1] * T**2,
                         x_dr[2] + a_h[k, 0] * T, x_dr[3] + a_h[k, 1] * T])

    o = pd.DataFrame(data_log, columns=["name", "t", "E_fuz", "N_fuz", "vE_fuz", "vN_fuz",
                                     "E_imu", "N_imu", "sigma_pos", "state"])
    o["E_real"], o["N_real"] = d.E.values, d.N.values
    o["E_avl"], o["N_avl"] = z_all[:, 0], z_all[:, 1]
    o["err_fuz"] = np.hypot(o.E_fuz - o.E_real, o.N_fuz - o.N_real)
    o["err_imu"] = np.hypot(o.E_imu - o.E_real, o.N_imu - o.N_real)
    o["err_avl"] = np.hypot(o.E_avl - o.E_real, o.N_avl - o.N_real)
    o.to_csv(out_csv, index=False, encoding="utf-8-sig")

    def logger(e):
        e = e.dropna()
        return f"medyan {e.median():7.2f} m | RMSE {np.sqrt((e**2).mean()):8.2f} m | %95 {e.quantile(.95):8.2f} m | max {e.max():8.2f} m"

    print(f"IMU: {imu_csv}\nAVL: {avl_csv}")
    print(f"{n} frame ({n * T:.0f} s). Frames with AVL measurements: {has_z.sum()} (%{100 * has_z.mean():.1f})"
          f" → AVL_measurement {n_kabul}, not_AVL_measurement {n_red}")
    print(f"Only AVL: {logger(o.err_avl)}")
    print(f"Only IMU (drift, all frames)        : {logger(o.err_imu)}")
    print(f"Fusion (all frames)                  : {logger(o.err_fuz)}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
