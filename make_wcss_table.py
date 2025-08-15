# make_wcss_table.py  —— 生成 A.1 表（WCSS 与相对改进）
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# —— 常量与路径 ——
DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"
RANDOM_STATE = 42
N_INIT = 10
K_MIN, K_MAX = 1, 10

def load_and_scale(path: Path):
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])            # 不用目标列
    X_scaled = StandardScaler().fit_transform(X)
    return df, X_scaled

if __name__ == "__main__":
    _, X_scaled = load_and_scale(DATA_PATH)

    ks = list(range(K_MIN, K_MAX + 1))
    wcss = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        km.fit(X_scaled)
        wcss.append(float(km.inertia_))

    d_wcss = [np.nan] + [wcss[i-1] - wcss[i] for i in range(1, len(wcss))]
    rel_impr = [np.nan] + [100.0 * d_wcss[i] / wcss[i-1] for i in range(1, len(wcss))]

    out = pd.DataFrame({
        "k": ks,
        "WCSS(k)": wcss,
        "ΔWCSS (k-1→k)": d_wcss,
        "Rel. Verbesserung (%)": rel_impr
    })
    out_round = out.copy()
    out_round["WCSS(k)"] = out_round["WCSS(k)"].round(0)
    out_round["ΔWCSS (k-1→k)"] = out_round["ΔWCSS (k-1→k)"].round(0)
    out_round["Rel. Verbesserung (%)"] = out_round["Rel. Verbesserung (%)"].round(2)

    print("\n[Tabelle A.1] WCSS und relative Verbesserungen")
    print(out_round.to_string(index=False))

    # 可选导出
    # out_round.to_csv("A1_wcss_rel_improve.csv", index=False)

    # 直接复制到系统剪贴板（Windows/Mac 都可）
    out_round.to_clipboard(index=False, sep='\t')
    print("→ Tabelle A.1 已复制到剪贴板，直接到 Word/Excel 粘贴即可。")

