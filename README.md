# k-Means Fraud Screening (Proseminar)

Reproduzierbare Pipeline zu Kapitel 4–5 der Arbeit: **Elbow-Analyse**, **Clustergrößen** und **Hotspot-Analyse** (k = 9) inkl. Visualisierungen.

---

## Datenquelle

- **Datensatz:** *Credit Card Fraud Detection* (Dal Pozzolo et al., 2015), Kaggle  
  **Seite:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud  
- Die CSV wird **nicht** im Repository verteilt. Bitte lokal herunterladen (siehe unten).  
- Erwartete Datei: `./creditcard.csv` (im Projektordner neben den Skripten).

### Download per Kaggle-API (empfohlen)

1. Auf Kaggle unter **Account → Create New Token** die Datei `kaggle.json` erzeugen.  
2. Ablage der Datei:
   - Windows: `C:\Users\<IhrName>\.kaggle\kaggle.json`
   - macOS/Linux: `~/.kaggle/kaggle.json` und `chmod 600 ~/.kaggle/kaggle.json`
3. In einer Shell:
   ```bash
   pip install kaggle
   kaggle datasets download -d mlg-ulb/creditcardfraud
   unzip creditcardfraud.zip -d .
   rm -f creditcardfraud.zip
   # Danach liegt: ./creditcard.csv
