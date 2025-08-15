# make_table_k9_hotspot.py
# 生成：k=9 的簇规模 + 欺诈笔数 + 欺诈占比（并标出 Hotspot）

from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"
RANDOM_STATE = 42
N_INIT = 10
K = 9

def load_and_scale(path: Path):
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])          # 目标列不参与聚类
    X_scaled = StandardScaler().fit_transform(X)
    return df, X_scaled

if __name__ == "__main__":
    df, X_scaled = load_and_scale(DATA_PATH)

    km = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = km.fit_predict(X_scaled)
    df["Cluster"] = labels

    # 逐簇统计
    grp_all   = df.groupby("Cluster")
    counts    = grp_all.size()                              # 每簇总笔数
    fraud_cnt = grp_all["Class"].sum()                      # 每簇欺诈笔数（Class 为 0/1）
    fraud_pct = 100.0 * fraud_cnt / counts                  # 每簇欺诈占比 %
    share_pct = 100.0 * counts / len(df)                    # 每簇样本占比 %

    hot = int(fraud_pct.idxmax())                           # 欺诈占比最高的簇

    # 组装表格（按簇号升序）
    tab = pd.DataFrame({
        "Cluster": [f"C{i}" for i in counts.index],
        "Anzahl": counts.values,
        "Betrug (Anzahl)": fraud_cnt.values,
        "Betrugsanteil (%)": fraud_pct.round(2).values,
        "Anteil (%)": share_pct.round(2).values,
        "Hotspot": ["Ja" if i == hot else "" for i in counts.index]
    })

    print("\n[Tabelle 5-2] Clustergrößen und Betrugshäufigkeiten (k=9)")
    print(tab.to_string(index=False))

    # 复制到剪贴板（到 Word 先选中 6 列 × 10 行区域再粘贴；或先粘到正文后“将文字转换为表格…”）
    tab.to_clipboard(index=False, sep="\t")
    print(f"→ 已复制到剪贴板。Hotspot: C{hot}")

    # （可选）导出 LaTeX 并将 Hotspot 行加粗
    # t = tab.copy()
    # mask = t["Hotspot"] == "Ja"
    # for col in ["Cluster","Anzahl","Betrug (Anzahl)","Betrugsanteil (%)","Anteil (%)"]:
    #     t.loc[mask, col] = t.loc[mask, col].map(lambda x: f"\\textbf{{{x}}}")
    # with open("T5_2_k9_hotspot.tex","w",encoding="utf-8") as f:
    #     f.write(t.drop(columns=["Hotspot"]).to_latex(index=False, escape=False,
    #         caption="Clustergrößen und Betrugshäufigkeiten (k=9). Hotspot fett markiert.",
    #         label="tab:k9_hotspot"))
