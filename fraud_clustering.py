# -*- coding: utf-8 -*-
"""
Gesamter Workflow für k-Means-Clustering zur Bankbetrugserkennung:
- Daten laden und skalieren
- Bestimmung von k mit der Elbow-Methode (inkl. einfacher Auto-Erkennung)
- k-Means trainieren und Clusterlabels erzeugen
- PCA-Visualisierung mit:
    * benutzerdefinierter Farbpalette (Cluster 3 ≠ Cluster 4)
    * automatischer Legende
    * Hervorhebung des "Betrugs-Hotspots" als Outline
    * Projektion und Beschriftung der Cluster-Zentroiden
- Analyse des Betrugsanteils je Cluster
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


# ------------------------- Pfade & Konfiguration -------------------------

DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"

RANDOM_STATE = 42
N_INIT = 10              # explizit setzen (scikit-learn empfiehlt das)
K_MIN, K_MAX = 1, 10     # k-Bereich für die Elbow-Methode
SAVE_OUTPUT = True       # Ergebnisse optional als CSV speichern


# ------------------------- Hilfsfunktionen: Daten & k -------------------------

def load_and_scale(path: Path):
    """
    Lädt den Datensatz, trennt Zielvariable 'Class' ab und skaliert die Eingangsmerkmale.
    Rückgabe:
        df      : Original-DataFrame inkl. 'Class'
        X_scaled: skalierte Merkmalsmatrix (numpy array)
        features: Liste der verwendeten Feature-Namen
    """
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])      # Zielvariable nicht fürs Training verwenden
    features = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X_scaled, features


def elbow_wcss(X_scaled, k_min=1, k_max=10):
    """
    Berechnet WCSS (Within-Cluster Sum of Squares) für k in [k_min, k_max]
    und gibt die Liste zurück.
    """
    wcss = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        km.fit(X_scaled)
        wcss.append(km.inertia_)
    return wcss


def detect_elbow_k(wcss, k_min=1):
    """
    Sehr einfache Elbow-Erkennung über die 2. Differenz (Krümmung).
    Für Berichte darf die visuelle Beurteilung ergänzend herangezogen werden.
    """
    wcss = np.array(wcss)
    d1 = np.diff(wcss)
    d2 = np.diff(d1)
    if len(d2) == 0:
        return k_min
    elbow_idx = np.argmin(d2) + 2  # +2 wegen zweimaligem diff() und 1-basiertem k
    return max(k_min, int(elbow_idx))


def plot_elbow(wcss, k_min=1, k_max=10, k_elbow=None):
    """
    Plottet die Elbow-Kurve und markiert optional den automatisch erkannten Knickpunkt.
    """
    ks = list(range(k_min, k_max + 1))
    plt.figure(figsize=(7, 5))
    plt.plot(ks, wcss, marker='o')
    plt.xlabel("Anzahl Cluster (k)")
    plt.ylabel("WCSS")
    plt.title("Elbow-Methode zur Bestimmung von k")
    if k_elbow is not None and k_elbow in ks:
        plt.axvline(k_elbow, color='tab:red', linestyle='--', label=f"Elbow (k={k_elbow})")
        plt.legend()
    plt.tight_layout()
    plt.show()


def plot_wcss_and_derivatives(wcss, k_min=1, k_max=10, k_elbow=None, smooth=False, win=3):
    """
    Visualisierung:
      1) WCSS-Kurve
      2) Erste Differenz ΔWCSS (Abnahme zwischen benachbarten k-Werten)
      3) Zweite Differenz d2 (≈ zweite Ableitung / Krümmung)
    Optionale Glättung (gleitender Durchschnitt), um Rauschen zu reduzieren.
    """
    wcss = np.asarray(wcss, dtype=float)

    def moving_avg(x, w):
        if w <= 1: return x
        return np.convolve(x, np.ones(w)/w, mode="same")

    wcss_plot = moving_avg(wcss, win) if (smooth and win > 1) else wcss
    d1 = - np.diff(wcss_plot)                       # Erste Differenz (k_min+1 ... k_max)
    d2 = np.diff(d1)                              # Zweite Differenz (k_min+2 ... k_max)

    ks_wcss = np.arange(k_min, k_max+1)
    ks_d1   = np.arange(k_min+1, k_max+1)
    ks_d2   = np.arange(k_min+2, k_max+1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # (1) WCSS
    axes[0].plot(ks_wcss, wcss_plot, marker='o')
    axes[0].set_title("WCSS")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("WCSS")
    if k_elbow is not None:
        axes[0].axvline(k_elbow, color='tab:red', ls='--', label=f"Elbow (k={k_elbow})")
        axes[0].legend()

    # (2) Erste Differenz: sollte nach rechts kleiner werden → abnehmender Grenznutzen
    axes[1].plot(ks_d1, d1, marker='o')
    axes[1].set_title("ΔWCSS (erste Differenz)")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("ΔWCSS")

    # (3) Zweite Differenz: Minimum ≈ größte Krümmung (Ellenbogen)
    axes[2].plot(ks_d2, d2, marker='o')
    axes[2].set_title("zweite Differenz (≈ 2. Ableitung)")
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("d2")
    if k_elbow is not None and k_elbow in ks_d2:
        axes[2].axvline(k_elbow, color='tab:red', ls='--')

    plt.tight_layout()
    plt.show()


def fit_kmeans(X_scaled, k):
    """
    Trainiert k-Means mit gegebener Clusterzahl k und gibt Modell & Labels zurück.
    """
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = km.fit_predict(X_scaled)
    return km, labels


# ------------------------- Farben, PCA-Visualisierung, Overlays -------------------------

def _make_cluster_colors(n_clusters: int) -> ListedColormap:
    """
    Erzeugt eine benutzerdefinierte Colormap mit klar unterscheidbaren Farben,
    insbesondere für Cluster 3 und 4 (Rot vs. Lila).
    """
    base = [
        "#1f77b4",  # 0  - blau
        "#ff7f0e",  # 1  - orange
        "#2ca02c",  # 2  - grün
        "#d62728",  # 3  - rot
        "#9467bd",  # 4  - lila  (bewusst ≠ rot)
        "#e377c2",  # 5  - pink
        "#7f7f7f",  # 6  - grau
        "#bcbd22",  # 7  - oliv
        "#17becf",  # 8  - cyan
        "#8c564b",  # 9  - braun (Reserve)
    ]
    if n_clusters <= len(base):
        colors = base[:n_clusters]
    else:
        reps = int(np.ceil(n_clusters / len(base)))
        colors = (base * reps)[:n_clusters]
    return ListedColormap(colors)


def plot_pca_clusters_with_legend_custom(X_scaled, labels, title="PCA-Visualisierung der K-Means-Cluster"):
    """
    PCA auf 2D und Visualisierung mit benutzerdefinierter Farbpalette.
    - jede Cluster-ID erhält eine feste, gut unterscheidbare Farbe
    - automatische Legende
    Rückgabe:
        comps : 2D-PCA-Koordinaten der Datenpunkte
        pca   : trainiertes PCA-Objekt (für Projektion der Zentroiden)
        cmap  : verwendete Colormap (für konsistente Farben)
    """
    n_clusters = len(np.unique(labels))
    cmap = _make_cluster_colors(n_clusters)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    comps = pca.fit_transform(X_scaled)

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(comps[:, 0], comps[:, 1], c=labels, cmap=cmap, s=5)

    legend = plt.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    plt.gca().add_artist(legend)

    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title(title)
    plt.tight_layout()
    plt.show()

    return comps, pca, cmap


def highlight_hot_cluster_outline(comps, labels, hot_cluster, cmap):
    """
    Hebt den Cluster mit dem höchsten Betrugsanteil in der PCA-Projektion hervor,
    ohne Farben zu überschreiben (Outline: schwarze Ränder, keine Füllung).
    """
    plt.figure(figsize=(7, 5))
    base = plt.scatter(comps[:, 0], comps[:, 1], c=labels, s=5, cmap=cmap)
    legend = plt.legend(*base.legend_elements(), title="Cluster", loc="best")
    plt.gca().add_artist(legend)

    mask = (labels == hot_cluster)
    plt.scatter(
        comps[mask, 0], comps[mask, 1],
        facecolors='none', edgecolors='black', linewidths=0.8, s=28,
        label=f"Cluster {hot_cluster} (höchster Betrugsanteil)"
    )

    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("PCA-Visualisierung mit hervorgehobenem 'Betrugs-Hotspot'")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


def plot_centroids_on_pca(pca: PCA, kmeans: KMeans, cmap: ListedColormap):
    """
    Projiziert die k-Means-Zentroiden in den PCA-Raum und überlagert sie als markante Marker.
    - Farbe je Zentroid entspricht der Clusterfarbe (konsistent mit Datenpunkten)
    - Marker: großes 'X' mit schwarzem Rand; Beschriftung 'C0', 'C1', ...
    """
    centers = kmeans.cluster_centers_                 # Zentroiden im (skal.) Merkmalsraum
    centers_2d = pca.transform(centers)               # in PCA-Raum projizieren

    plt.figure(figsize=(7, 5))
    # Kleine Hintergrundhilfe: nur Achsen/Titel, keine Punkte, damit Overlays allein sichtbar sind
    plt.title("Zentroiden-Projektion im PCA-Raum")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")

    for i, (x, y) in enumerate(centers_2d):
        color = cmap(i)  # gleiche Farbe wie Cluster i
        plt.scatter([x], [y],
                    marker='X', s=180, c=[color],
                    edgecolors='black', linewidths=1.2, zorder=3)
        # leichte Textverschiebung für bessere Lesbarkeit
        plt.text(x + 0.3, y + 0.2, f"C{i}", fontsize=10, weight='bold', color='black')

    plt.tight_layout()
    plt.show()


# ------------------------- Betrugsanalyse -------------------------

def fraud_cluster_analysis(df_with_labels):
    """
    Berechnet pro Cluster den Betrugsanteil (mean von 'Class') und gibt:
        fraud_stats: DataFrame mit Anzahl, Betrugsanzahl, Anteil je Cluster
        hot_cluster: Cluster-ID mit höchstem Betrugsanteil
    """
    grp = df_with_labels.groupby("Cluster")["Class"]
    fraud_stats = pd.DataFrame({
        "Anzahl": grp.count(),
        "Betrug": grp.sum(),
        "Betrugsanteil": grp.mean()
    }).sort_values("Betrugsanteil", ascending=False)
    hot_cluster = fraud_stats.index[0]
    return fraud_stats, hot_cluster


# ------------------------- Hauptablauf -------------------------

if __name__ == "__main__":
    # 1) Daten laden & skalieren
    df, X_scaled, feature_names = load_and_scale(DATA_PATH)

    # 2) Elbow-Methode (WCSS berechnen + einfachen Knickpunkt detektieren)
    wcss = elbow_wcss(X_scaled, K_MIN, K_MAX)
    k_elbow = detect_elbow_k(wcss, K_MIN)
    print(f"[Info] Automatisch erkannter Elbow (heuristisch): k = {k_elbow}")
    plot_elbow(wcss, K_MIN, K_MAX, k_elbow)
    plot_wcss_and_derivatives(wcss, K_MIN, K_MAX, k_elbow, smooth=False, win=3)

    # 3) k-Means mit (heuristischem) k trainieren
    k_opt = k_elbow        # ggf. manuell anpassen, z. B. k_opt = 9
    kmeans, labels = fit_kmeans(X_scaled, k_opt)

    # Cluster-Infos zur Kontrolle
    unique_labels = np.unique(labels)
    print("Cluster-Labels:", unique_labels)
    print("Anzahl der Cluster:", len(unique_labels))

    # 4) Labels dem Original-DataFrame hinzufügen
    df["Cluster"] = labels

    # 5) PCA-Visualisierung (benutzerdefinierte Farben + Legende)
    comps, pca, cmap = plot_pca_clusters_with_legend_custom(X_scaled, labels)

    # 6) Betrugsanalyse je Cluster
    fraud_stats, hot = fraud_cluster_analysis(df)
    print("\n[Betrugsanteil pro Cluster]")
    print(fraud_stats)
    print(f"\n[Hotspot] Cluster mit höchstem Betrugsanteil: {hot}")

    # 7) Hotspot im PCA-Plot als Outline hervorheben（顏色不被覆蓋）
    highlight_hot_cluster_outline(comps, labels, hot, cmap)

    # 8) Zentroiden (k-Means cluster centers) in PCA-Raum projizieren und beschriften
    plot_centroids_on_pca(pca, kmeans, cmap)

    # 9) Ergebnisse optional speichern
    if SAVE_OUTPUT:
        out_path = Path(__file__).resolve().parent / "clustered_output.csv"
        df.to_csv(out_path, index=False)
        print(f"\n[Info] Ergebnisse gespeichert: {out_path}")
