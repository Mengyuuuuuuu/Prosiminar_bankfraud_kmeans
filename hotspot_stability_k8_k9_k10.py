# appendix_A3_hotspot_stability.py
# 生成 A.3：Hotspot 在 k=8/9/10 的稳定性（欺诈率、Flag-Rate、Recall + 与 C4@k=9 的 Jaccard 重叠）

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"
RANDOM_STATE = 42
N_INIT = 10

def load_and_scale(path: Path):
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])
    X_scaled = StandardScaler().fit_transform(X)
    return df, X_scaled

def hotspot_stats(df: pd.DataFrame, X_scaled: np.ndarray, k: int):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = km.fit_predict(X_scaled)

    tmp = df.copy()
    tmp["cluster"] = labels
    g = tmp.groupby("cluster")["Class"]

    fraud_rate_pct = g.mean() * 100.0          # 各簇欺诈率 %
    hot = int(fraud_rate_pct.idxmax())         # Hotspot 簇 id

    # ↓ 用 np.sum 避免 PyCharm 对 bool.sum() 的误判
    size = int(np.sum(labels == hot))          # Hotspot 样本数
    fraud_hits = int(g.sum().loc[hot])         # Hotspot 中的欺诈笔数
    precision = float(fraud_rate_pct.loc[hot]) # = 簇内欺诈率 (%)
    flag_rate = 100.0 * size / len(df)         # 占比 (%)
    recall = 100.0 * fraud_hits / int(df["Class"].sum())  # 覆盖的欺诈占比 (%)

    hot_index = set(np.where(labels == hot)[0])  # Hotspot 的样本索引，用于重叠度

    return {
        "k": k, "hot_id": hot, "size": size,
        "precision_%": round(precision, 2),
        "flag_rate_%": round(flag_rate, 2),
        "recall_%": round(recall, 2),
        "hot_index": hot_index
    }

def jaccard(A: set, B: set) -> float:
    u = A | B
    return round(len(A & B) / len(u), 2) if u else 0.0

if __name__ == "__main__":
    df, X_scaled = load_and_scale(DATA_PATH)

    s8  = hotspot_stats(df, X_scaled, 8)
    s9  = hotspot_stats(df, X_scaled, 9)
    s10 = hotspot_stats(df, X_scaled, 10)

    jac_8_9  = jaccard(s8["hot_index"],  s9["hot_index"])
    jac_10_9 = jaccard(s10["hot_index"], s9["hot_index"])

    out = pd.DataFrame([
        {"k": 8,  "Hotspot-ID": f"C{s8['hot_id']}",  "Anzahl": s8["size"],
         "Betrugsanteil (%)": s8["precision_%"], "Flag-Rate (%)": s8["flag_rate_%"],
         "Recall (%)": s8["recall_%"], "Jaccard zu C4@k=9": jac_8_9},
        {"k": 9,  "Hotspot-ID": f"C{s9['hot_id']}",  "Anzahl": s9["size"],
         "Betrugsanteil (%)": s9["precision_%"], "Flag-Rate (%)": s9["flag_rate_%"],
         "Recall (%)": s9["recall_%"], "Jaccard zu C4@k=9": 1.00},
        {"k": 10, "Hotspot-ID": f"C{s10['hot_id']}", "Anzahl": s10["size"],
         "Betrugsanteil (%)": s10["precision_%"], "Flag-Rate (%)": s10["flag_rate_%"],
         "Recall (%)": s10["recall_%"], "Jaccard zu C4@k=9": jac_10_9},
    ])

    print("\n[Tabelle A.2] Stabilität des Hotspots über k")
    print(out.to_string(index=False))

    # 复制到剪贴板（Word/Excel 先选好等大的单元格区域再粘贴）
    try:
        out.to_clipboard(index=False, sep="\t")
        print("→ Tabelle A.2 已复制到剪贴板。")
    except Exception as e:
        out.to_csv("A3_hotspot_stability.csv", index=False)
        print(f"(剪贴板不可用，已导出 CSV) {e}")
