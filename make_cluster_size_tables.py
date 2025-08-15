# make_cluster_table_k8_k9_k10_full.py
# 生成合并表：k=8/9/10 的 Cluster → 数量、占比、欺诈笔数与占比，并标注 Hotspot

from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"
RANDOM_STATE = 42
N_INIT = 10

def load_and_scale(path: Path):
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])
    Xs = StandardScaler().fit_transform(X)
    return df, Xs

def table_for_k(df: pd.DataFrame, X_scaled, k: int) -> pd.DataFrame:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = km.fit_predict(X_scaled)
    tmp = df.copy()
    tmp["Cluster"] = labels

    g = tmp.groupby("Cluster")
    counts = g.size()
    share = 100.0 * counts / len(df)
    fraud_n = g["Class"].sum()
    fraud_pct = 100.0 * g["Class"].mean()

    hot = int(fraud_pct.idxmax())  # 该 k 的热点簇编号

    tab = pd.DataFrame({
        "k": k,
        "Cluster": [f"C{i}" for i in counts.index],
        "Anzahl": counts.values,
        "Anteil (%)": share.round(2).values,
        "Betrug (Anzahl)": fraud_n.values,
        "Betrugsanteil (%)": fraud_pct.round(2).values,
        "Hotspot": ["Ja" if i == hot else "" for i in counts.index],
    })
    return tab

if __name__ == "__main__":
    df, Xs = load_and_scale(DATA_PATH)

    combined = pd.concat([table_for_k(df, Xs, k) for k in (8, 9, 10)],
                         ignore_index=True)

    # 想让 k=8、9、10 分段显示，可按需要再排序
    combined = combined.sort_values(["k", "Cluster"]).reset_index(drop=True)

    print("\n[Anhang] Clustergrößen + Betrug je Cluster (k=8/9/10)")
    print(combined.to_string(index=False))

    # 复制到剪贴板：Word/Excel 先选好 7 列 × (行数) 的区域，再粘贴
    try:
        combined.to_clipboard(index=False, sep="\t")
        print("→ 已复制到剪贴板。")
    except Exception as e:
        combined.to_csv("A2_plus_k8910.csv", index=False)
        print(f"(剪贴板不可用，已导出 CSV) {e}")

    # 可选：导出 Excel
    # combined.to_excel("A2_plus_k8910.xlsx", index=False)
