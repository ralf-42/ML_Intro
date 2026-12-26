---
layout: default
title: Klassifizierung
parent: Modelle bewerten
grand_parent: Konzepte
nav_order: 2
description: Metriken und Methoden zur Bewertung von Klassifikationsmodellen – von der Confusion Matrix bis zur ROC-Kurve
has_toc: true
---

# Bewertung Klassifizierung
{: .no_toc }

> **Klassifikationsmodelle erfordern spezifische Metriken zur Leistungsbewertung.**<br>
>  Dieses Kapitel behandelt die wichtigsten Werkzeuge: Confusion Matrix, Precision, Recall, F1-Score, Cohen's Kappa, ROC-Kurve und AUC. Besondere Aufmerksamkeit gilt dem Umgang mit unausgewogenen Datensätzen.

---

**Ausprobieren**

- [Entscheidungsschwelle]({{ '/visualisierungen/threshold/' | relative_url }}) – Wie verändern sich die Zahl der Fehlalarme und der Anteil erkannter positiver Fälle, wenn die Schwelle für die positive Klasse sinkt?

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Confusion Matrix

Die Konfusionsmatrix (Confusion Matrix) stellt die vorhergesagten Klassen den tatsächlichen Klassen gegenüber. So wird sichtbar, welche Klassen das Modell häufig verwechselt.

> [!NOTE] Ausgangspunkt<br>
> Viele Klassifikationsmetriken sind direkte Ableitungen aus TP, FP, TN und FN der Confusion Matrix.

### Aufbau der binären Confusion Matrix

```mermaid
flowchart TB
    subgraph matrix["<b>Confusion Matrix"]
    
		subgraph row2["Predicted: <b>Negative"]
            FN["✗ False Negative<br/>(FN)<br/>Fälschlich als negativ erkannt<br/><i>Typ-II-Fehler</i>"]
            TN["✓ True Negative<br/>(TN)<br/>Richtig als negativ erkannt"]
        end
        subgraph row1["Predicted: <b>Positive"]
            TP["✓ True Positive<br/>(TP)<br/>Richtig als positiv erkannt"]
            FP["✗ False Positive<br/>(FP)<br/>Fälschlich als positiv erkannt<br/><i>Typ-I-Fehler</i>"]
        end

    end

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class TP,TN output;
    class FP,FN stop;
```

### Die vier Kategorien

| Kategorie | Beschreibung | Beispiel (Spam-Erkennung) |
|-----------|--------------|---------------------------|
| **True Positive (TP)** | Positives Ergebnis vorhergesagt, tatsächlich positiv | Spam korrekt als Spam erkannt |
| **False Positive (FP)** | Positives Ergebnis vorhergesagt, tatsächlich negativ | Normale E-Mail fälschlich als Spam markiert |
| **True Negative (TN)** | Negatives Ergebnis vorhergesagt, tatsächlich negativ | Normale E-Mail korrekt durchgelassen |
| **False Negative (FN)** | Negatives Ergebnis vorhergesagt, tatsächlich positiv | Spam fälschlich als normale E-Mail durchgelassen |

### Implementierung mit scikit-learn

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Confusion Matrix berechnen
cm = confusion_matrix(target_test, target_pred)
print("Confusion Matrix:")
print(cm)

# Visualisierung
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Negativ', 'Positiv'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show()
```

---

## Metriken aus der Confusion Matrix

Aus den vier Grundwerten der Confusion Matrix lassen sich Kennzahlen ableiten, die jeweils andere Fehlerarten gewichten.

### Accuracy (Genauigkeit)

Die Accuracy misst den Anteil aller **korrekten Vorhersagen** an der Gesamtzahl der Fälle.

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(target_test, target_pred)
print(f"Accuracy: {accuracy:.4f}")
```

> [!WARNING] Accuracy-Falle bei Imbalance<br>
> Ein Modell kann hohe Accuracy erreichen und trotzdem die relevante Minderheitsklasse kaum erkennen.

### Precision (Relevanz/Präzision)

Die Precision gibt an, wie viele der als **positiv vorhergesagten Fälle tatsächlich positiv** sind.

$$\text{Precision} = \frac{TP}{TP + FP}$$

```python
from sklearn.metrics import precision_score

precision = precision_score(target_test, target_pred)
print(f"Precision: {precision:.4f}")
```

**Wann ist Precision wichtig?**
- Wenn **False Positives teuer oder problematisch** sind
- Beispiel: Spam-Filter (normale E-Mails sollen nicht blockiert werden)
- Beispiel: Qualitätskontrolle (gute Produkte sollen nicht aussortiert werden)

### Recall (Sensitivität/Trefferquote)

Der Recall gibt an, wie viele der **tatsächlich positiven Fälle korrekt** erkannt wurden.

$$\text{Recall} = \frac{TP}{TP + FN}$$

```python
from sklearn.metrics import recall_score

recall = recall_score(target_test, target_pred)
print(f"Recall: {recall:.4f}")
```

**Wann ist Recall wichtig?**
- Wenn **False Negatives teuer oder gefährlich** sind
- Beispiel: Krankheitsdiagnose (Kranke sollen nicht übersehen werden)
- Beispiel: Betrugserkennung (Betrug soll nicht unentdeckt bleiben)

### F1-Score

Der F1-Score ist das **harmonische Mittel aus Precision und Recall** und fasst beide Kennzahlen in einem Wert zusammen.

$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

```python
from sklearn.metrics import f1_score

f1 = f1_score(target_test, target_pred)
print(f"F1-Score: {f1:.4f}")
```

**Interpretation:** Der F1-Score ist besonders nützlich, wenn ein Gleichgewicht zwischen Precision und Recall gewünscht ist und die Klassen unausgewogen sind.

### Beispielrechnung

Gegeben sei folgende Confusion Matrix:

|  | Predicted: Positiv | Predicted: Negativ |
|---|:---:|:---:|
| **Actual: Positiv** | TP = 20 | FN = 3 |
| **Actual: Negativ** | FP = 5 | TN = 15 |

**Berechnungen:**

- **Accuracy:** (20 + 15) / (20 + 15 + 5 + 3) = 35 / 43 ≈ **0.81**
- **Precision:** 20 / (20 + 5) = 20 / 25 = **0.80**
- **Recall:** 20 / (20 + 3) = 20 / 23 ≈ **0.87**
- **F1-Score:** 2 × (0.80 × 0.87) / (0.80 + 0.87) ≈ **0.83**

### Kompletter Classification Report

```python
from sklearn.metrics import classification_report

print(classification_report(target_test, target_pred, target_names=['Negativ', 'Positiv']))
```

**Beispielausgabe:**

```
              precision    recall  f1-score   support

     Negativ       0.83      0.75      0.79        20
     Positiv       0.80      0.87      0.83        23

    accuracy                           0.81        43
   macro avg       0.82      0.81      0.81        43
weighted avg       0.82      0.81      0.81        43
```

---

## Multi-Class Confusion Matrix

Bei Klassifikationsproblemen mit mehr als zwei Klassen wird die Confusion Matrix entsprechend erweitert. Die Berechnung der Metriken erfolgt dann klassenweise.

<img src="https://raw.githubusercontent.com/ralf-42/ML_Intro/main/07_image/multi_confusion_matrix.png" class="logo" width="650"/>

### Berechnung für einzelne Klassen

Bei Multi-Class-Problemen werden TP, TN, FP und FN für jede Klasse einzeln berechnet:

**Beispiel für Klasse "Apple" aus der obigen Matrix:**

| Metrik | Berechnung                                  | Ergebnis          |
| ------ | ------------------------------------------- | ----------------- |
| **TP** | Korrekt als Apple klassifiziert             | 7                 |
| **FN** | Apple, aber als andere Klasse klassifiziert | 1 + 3 = 4         |
| **FP** | Andere Klasse, aber als Apple klassifiziert | 8 + 9 = 17        |
| **TN** | Andere Klasse, korrekt nicht als Apple      | 2 + 3 + 2 + 1 = 8 |

### Implementierung

```python
from sklearn.metrics import confusion_matrix, classification_report

# Multi-Class Confusion Matrix
cm = confusion_matrix(target_test, target_pred)
print("Confusion Matrix:")
print(cm)

# Classification Report für alle Klassen
print("\nClassification Report:")
print(classification_report(target_test, target_pred, target_names=['Apple', 'Orange', 'Banana']))
```

### Aggregationsstrategien

Bei Multi-Class-Problemen gibt es verschiedene Möglichkeiten, die Metriken zu aggregieren:

| Strategie | Beschreibung | Verwendung |
|-----------|--------------|------------|
| **Macro Average** | Ungewichteter Durchschnitt aller Klassen | Wenn alle Klassen gleich wichtig sind |
| **Weighted Average** | Gewichtet nach Klassenhäufigkeit | Bei unausgewogenen Klassen |
| **Micro Average** | Gesamtsumme aller TP, FP, FN | Für Gesamtleistung |

```python
from sklearn.metrics import f1_score

for strategy in ['macro', 'weighted', 'micro']:
    score = f1_score(target_test, target_pred, average=strategy)
    print(f"F1-Score ({strategy}): {score:.4f}")
```
---

## Cohen's Kappa

Cohen's Kappa berücksichtigt im Unterschied zur Accuracy, wie oft die Zuordnungen schon durch Zufall übereinstimmen würden. Das ist besonders bei ungleich verteilten Klassen hilfreich.

### Interpretation

| Kappa-Wert | Interpretation |
|------------|----------------|
| κ < 0.0 | Schlechte Übereinstimmung (schlechter als Zufall) |
| κ ≤ 0.2 | Leichte Übereinstimmung |
| κ ≤ 0.4 | Ausreichende Übereinstimmung |
| κ ≤ 0.6 | Moderate Übereinstimmung |
| κ ≤ 0.8 | Beachtliche Übereinstimmung |
| κ > 0.8 | (Fast) vollständige Übereinstimmung |

### Berechnung

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

Wobei:
- $p_o$ = beobachtete Übereinstimmung (Accuracy)
- $p_e$ = erwartete zufällige Übereinstimmung

### Implementierung

```python
from sklearn.metrics import cohen_kappa_score

kappa = cohen_kappa_score(target_test, target_pred)
print(f"Cohen's Kappa: {kappa:.4f}")
```

### Vorteile gegenüber Accuracy

```python
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score

# Unausgewogene Klassen: 95% negativ (0), 5% positiv (1)
target_true = np.array([0] * 95 + [1] * 5)
target_dummy = np.zeros_like(target_true)  # Sagt immer Klasse 0 vorher

print(f"Accuracy:      {accuracy_score(target_true, target_dummy):.4f}")
print(f"Cohen's Kappa: {cohen_kappa_score(target_true, target_dummy):.4f}")
```
---

## ROC-Kurve (Receiver Operating Characteristic)

Die ROC-Kurve zeigt, wie sich **Trefferquote und Falsch-Positiv-Rate** mit der Entscheidungsschwelle verändern.

### Grundkonzept

Die ROC-Kurve trägt die **False Positive Rate (FPR)** auf der x-Achse gegen die **True Positive Rate (TPR)** auf der y-Achse für alle möglichen Entscheidungsschwellen ab. Die Diagonale entspricht einer zufälligen Zuordnung; je näher die Kurve an der linken oberen Ecke liegt, desto besser trennt das Modell.

### Sensitivität und Spezifität

| Metrik                  | Formel                          | Beschreibung                                                |
| ----------------------- | ------------------------------- | ----------------------------------------------------------- |
| **Sensitivität (TPR)**  | TP / (TP + FN)                  | Anteil der korrekt erkannten positiven Fälle                |
| **Spezifität (TNR)**    | TN / (TN + FP)                  | Anteil der korrekt erkannten negativen Fälle                |
| **False Positive Rate** | FP / (FP + TN) = 1 - Spezifität | Anteil der fälschlich als positiv erkannten negativen Fälle |

### Implementierung

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Wahrscheinlichkeiten der positiven Klasse
target_prob = model.predict_proba(data_test)[:, 1]

# ROC-Kurve und AUC berechnen
fpr, tpr, thresholds = roc_curve(target_test, target_prob)
auc = roc_auc_score(target_test, target_prob)

# Visualisierung
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"ROC-Kurve (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Zufall (AUC = 0.5)")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC-Kurve")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()
```

### Schwellenwert-Optimierung

Der Standard-Schwellenwert von 0.5 ist nicht immer optimal. Je nach Anwendungsfall kann ein anderer Schwellenwert sinnvoller sein.

```python
from sklearn.metrics import precision_score, recall_score

# Vorhersagen für verschiedene Schwellenwerte vergleichen
for threshold in [0.3, 0.5, 0.7]:
    target_pred_custom = (target_prob >= threshold).astype(int)
    precision = precision_score(target_test, target_pred_custom)
    recall = recall_score(target_test, target_pred_custom)
    print(f"Schwelle {threshold:.1f} -> Precision: {precision:.3f}, Recall: {recall:.3f}")
```

**Beispiel: Krebsdiagnose**

Bei einem Test auf eine ernsthafte, aber behandelbare Krankheit wie Krebs:

- **Hohe Sensitivität (TPR):** Fast alle tatsächlichen Fälle werden erkannt
- **Akzeptierte höhere FPR:** Einige Gesunde werden fälschlich positiv getestet

Dies ist vertretbar, weil:
1. Ein übersehener Krebsfall (FN) kann tödlich sein
2. Ein falscher Alarm (FP) führt "nur" zu weiteren Tests

### Optimalen Schwellenwert finden

```python
import numpy as np
from sklearn.metrics import roc_curve

# Youden's J-Statistik: J = TPR - FPR maximieren
fpr, tpr, thresholds = roc_curve(target_test, target_prob)
j_scores = tpr - fpr
best_idx = np.argmax(j_scores)
best_threshold = thresholds[best_idx]

print(f"Optimaler Schwellenwert (Youden's J): {best_threshold:.3f}")
print(f"TPR: {tpr[best_idx]:.3f}, FPR: {fpr[best_idx]:.3f}")
```
---

## Area Under the Curve (AUC)

Die AUC (Area Under the ROC Curve) fasst die **Leistung eines Klassifikators** in einer einzigen Zahl zusammen.

### Interpretation

| AUC-Wert  | Interpretation                          |
| --------- | --------------------------------------- |
| 0.5       | Keine Unterscheidungsfähigkeit (Zufall) |
| 0.6 - 0.7 | Schwache Trennschärfe/Diskriminierung   |
| 0.7 - 0.8 | Akzeptable Trennschärfe                 |
| 0.8 - 0.9 | Gute Trennschärfe                       |
| > 0.9     | Exzellente Trennschärfe                 |

### Vorteile der AUC

1. **Schwellenwert-unabhängig:** Bewertet die gesamte ROC-Kurve
2. **Vergleichbarkeit:** Ermöglicht einfachen Modellvergleich
3. **Robust:** Weniger anfällig für Klassenungleichgewichte als Accuracy

### Implementierung

```python
from sklearn.metrics import roc_auc_score

target_prob = model.predict_proba(data_test)[:, 1]
auc = roc_auc_score(target_test, target_prob)
print(f"ROC-AUC: {auc:.4f}")
```

### Modellvergleich mit AUC

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

for name, clf in models.items():
    clf.fit(data_train, target_train)
    probs = clf.predict_proba(data_test)[:, 1]
    auc = roc_auc_score(target_test, probs)
    print(f"{name:20s} -> AUC: {auc:.4f}")
```
---

## Umgang mit unausgewogenen Klassen

> [!WARNING] Geschäftsrisiko<br>
> Bei unausgewogenen Klassen führt die falsche Metrik oft zu teuren Fehlentscheidungen im Betrieb.

> [!TIP] Metrik nach Kostenmodell wählen<br>
> Wenn False Negatives kritisch sind, Recall priorisieren; wenn False Positives teuer sind, Precision priorisieren.

Bei unausgewogenen Datensätzen (Imbalanced Classification) sind Standard-Metriken oft irreführend. Die Metrik sollte daher zum Fehlerkostenmodell passen.

### Entscheidungsbaum zur Metrikauswahl

```mermaid
flowchart TD
    Q1{"Klassen ausgewogen?"}
    Q1 -->|Ja| A1["Accuracy & F1-Score"]
    Q1 -->|Nein| Q2{"Fehlerkosten unterschiedlich?"}
    Q2 -->|False Negatives teuer| A2["Recall priorisieren"]
    Q2 -->|False Positives teuer| A3["Precision priorisieren"]
    Q2 -->|Gleichgewichtet| Q3{"Sehr seltene positive Klasse?"}
    Q3 -->|Ja| A4["PR-Kurve & Average Precision"]
    Q3 -->|Nein| A5["F1-Score, AUC & Cohen's Kappa"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    class A1,A2,A3,A4,A5 output;
```

### Empfehlungen nach Anwendungsfall

| Anwendungsfall | Empfohlene Metrik | Begründung |
|----------------|-------------------|------------|
| **Medizinische Diagnose** | Recall + Spezifität | Kranke nicht übersehen |
| **Spam-Erkennung** | Precision + F1 | Normale E-Mails nicht blockieren |
| **Betrugserkennung** | Recall + AUC | Betrug nicht durchlassen |
| **Qualitätskontrolle** | Precision + Recall | Balance je nach Kosten |
| **Kreditwürdigkeit** | AUC + F1 | Ranking und Gesamtleistung |

### Precision-Recall-Kurve als Alternative

Bei stark unausgewogenen Daten kann die Precision-Recall-Kurve informativer sein als die ROC-Kurve:

```python
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

target_prob = model.predict_proba(data_test)[:, 1]
precision, recall, _ = precision_recall_curve(target_test, target_prob)
ap = average_precision_score(target_test, target_prob)

plt.figure(figsize=(6, 5))
plt.plot(recall, precision, label=f"PR-Kurve (AP = {ap:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall-Kurve")
plt.legend(loc="lower left")
plt.grid(True, alpha=0.3)
plt.show()
```
---

## Zusammenfassung: Metrik-Übersicht

> [!SUCCESS] Mindeststandard<br>
> Neben Accuracy immer mindestens Precision, Recall, F1 und eine klassenbezogene Auswertung berichten.

### Quick Reference: Wann welche Metrik?

| Situation | Empfohlene Metrik(en) |
|-----------|----------------------|
| Ausgewogene Klassen | Accuracy, F1-Score |
| Unausgewogene Klassen | F1-Score, AUC, Cohen's Kappa |
| Kosten unterschiedlich | Precision oder Recall (je nach Kosten) |
| Modellvergleich | AUC |
| Schwellenwert-Optimierung | ROC-Kurve mit Youden's J |
| Sehr seltene positive Klasse | PR-Kurve, Average Precision |

### Komplettes Evaluations-Template

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    roc_auc_score,
    classification_report,
)

# 1. Beispieldaten erzeugen und aufteilen
data, target = make_classification(
    n_samples=500, n_features=10, weights=[0.7, 0.3], random_state=42
)
data_train, data_test, target_train, target_test = train_test_split(
    data, target, test_size=0.2, stratify=target, random_state=42
)

# 2. Modell trainieren und Vorhersagen erzeugen
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(data_train, target_train)
target_pred = model.predict(data_test)
target_prob = model.predict_proba(data_test)[:, 1]

# 3. Kennzahlen ausgeben
print(f"Accuracy:      {accuracy_score(target_test, target_pred):.4f}")
print(f"Precision:     {precision_score(target_test, target_pred):.4f}")
print(f"Recall:        {recall_score(target_test, target_pred):.4f}")
print(f"F1-Score:      {f1_score(target_test, target_pred):.4f}")
print(f"Cohen's Kappa: {cohen_kappa_score(target_test, target_pred):.4f}")
print(f"ROC-AUC:       {roc_auc_score(target_test, target_prob):.4f}")
print("\nClassification Report:")
print(classification_report(target_test, target_pred, target_names=['Negativ', 'Positiv']))
```
---

## Weiterführende Themen

- **Cross-Validation:** Robustere Schätzung der Metriken durch mehrfache Splits
- **Learning Curves:** Diagnose von Over-/Underfitting
- **Calibration:** Zuverlässigkeit der Wahrscheinlichkeitsvorhersagen
- **Cost-Sensitive Learning:** Berücksichtigung unterschiedlicher Fehlerkosten

---

## Abgrenzung zu verwandten Dokumenten

| Thema                                                | Abgrenzung                                                                                                    |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| [Bewertung: Regression](./bewertung_regression.html) | Klassifikations-Metriken für kategoriale Vorhersagen; Regressions-Metriken für kontinuierliche Werte        |
| [Overfitting](./overfitting.html)                    | Klassifikations-Metriken quantifizieren Vorhersagegüte; Overfitting erkennt man an der Train-Test-Diskrepanz |
| [Cross-Validation](./cross_validation.html)          | Cross-Validation ist die Evaluierungsmethodik; Klassifikations-Metriken sind die Messgrößen dabei           |

---

**Version:** 1.2<br>
**Stand:** Dezember 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
