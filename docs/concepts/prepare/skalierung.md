---
layout: default
title: Skalierung
parent: Daten vorbereiten
grand_parent: Konzepte
nav_order: 5
description: Feature-Skalierung durch Normalisierung und Standardisierung für Machine Learning
has_toc: true
---

# Skalierung
{: .no_toc }

> **Feature-Skalierung ist ein kritischer Vorverarbeitungsschritt, der numerische Merkmale auf einen einheitlichen Wertebereich bringt.**<br>
> Sie verbessert die Konvergenz von Algorithmen und stellt sicher, dass alle Features gleichwertig in die Modellbildung einfließen.

---

**Ausprobieren**

- [Z-Score und Min-Max-Skalierung]({{ '/visualisierungen/standardisierung_normalisierung/' | relative_url }}) – Wie viel Platz bleibt den übrigen Werten auf der Min-Max-Skala, wenn dieselbe Stichprobe einmal mit und einmal ohne Ausreißer skaliert wird?

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Warum Skalierung notwendig ist

Machine-Learning-Algorithmen arbeiten mit numerischen Daten, deren Wertebereiche sich stark unterscheiden können. Ohne Skalierung können Features mit größeren Wertebereichen die Modellbildung dominieren.

### Das Problem unterschiedlicher Wertebereiche

Ein einfaches Beispiel mit zwei Features:

| Feature | Wertebereich | Beispielwerte |
|---------|--------------|---------------|
| Alter | 18 - 80 | 25, 45, 67 |
| Einkommen | 20.000 - 500.000 | 35.000, 120.000, 280.000 |

Das Einkommen hat einen deutlich größeren Wertebereich als das Alter. Bei vielen Algorithmen führt dies dazu, dass das Einkommen einen unverhältnismäßig hohen Einfluss auf die Vorhersage hat – nicht weil es wichtiger ist, sondern allein aufgrund seiner numerischen Größe.

### Auswirkungen fehlender Skalierung

```mermaid
flowchart TD
    A[Unskalierte Daten] --> B{Algorithmus-Typ}
    
    B --> C[Distanzbasiert<br/>k-NN, k-Means]
    B --> D[Gradientenbasiert<br/>Neuronale Netze, SGD]
    B --> E[Regularisiert<br/>Ridge, Lasso]
    B --> F[Baumbasiert<br/>Decision Tree, Random Forest]
    
    C --> G[❌ Stark betroffen<br/>Distanzen verzerrt]
    D --> H[❌ Stark betroffen<br/>Langsame Konvergenz]
    E --> I[❌ Stark betroffen<br/>Unfaire Bestrafung]
    F --> J[✅ Nicht betroffen<br/>Splitpunkte unabhängig]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class J output;
    class G,H,I stop;
```

---

## Effekte der Skalierung

Die Skalierung von Features hat mehrere positive Auswirkungen auf den Machine-Learning-Prozess:

### 1. Faire Gewichtung der Features

Ohne Skalierung werden die Regressionskoeffizienten **direkt** von der Größenordnung der Features beeinflusst. Ein Feature mit Werten im Millionenbereich erhält automatisch einen kleinen Koeffizienten, während ein Feature mit Werten zwischen 0 und 1 einen großen Koeffizienten erhält – unabhängig von ihrer tatsächlichen Wichtigkeit.

### 2. Schnellere Konvergenz

Viele Optimierungsalgorithmen (wie Gradient Descent) konvergieren schneller, wenn alle Features ähnliche Wertebereiche haben. Bei unterschiedlichen Skalen kann der Gradient in einer Dimension sehr steil und in einer anderen sehr flach sein, was zu ineffizienten Lernpfaden führt.

### 3. Verbesserte Modellperformance

Durch Skalierung können Algorithmen die tatsächlichen Zusammenhänge in den Daten besser erfassen, was zu genaueren Vorhersagen führt.

---

## Die zwei Hauptmethoden

Es gibt zwei grundlegende Ansätze zur Feature-Skalierung: **Normalisierung** (Min-Max-Skalierung) und **Standardisierung** (Z-Score-Normalisierung).

```mermaid
flowchart LR
    subgraph input[Eingabe]
        A[Originaldaten<br/>z.B. 20, 45, 80, 150]
    end
    
    subgraph methods[Methoden]
        B[<b>Normalisierung</b><br/>Min-Max]
        C[<b>Standardisierung</b><br/>Z-Score]
    end
    
    subgraph output[Ausgabe]
        D[Werte in 0,1<br/>z.B. 0.0, 0.19, 0.46, 1.0]
        E[Werte um 0<br/>z.B. -1.2, -0.5, 0.3, 1.4]
    end
    
    A --> B
    A --> C
    B --> D
    C --> E

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class A input;
    class D,E output;
```

---

## Normalisierung (Min-Max-Skalierung)

Die Normalisierung transformiert alle Werte linear in einen festen Bereich, typischerweise [0, 1].

### Formel

$$x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

Dabei ist:
- $x$ der ursprüngliche Wert
- $x_{min}$ der kleinste Wert im Feature
- $x_{max}$ der größte Wert im Feature

### Eigenschaften

| Aspekt | Beschreibung |
|--------|--------------|
| **Wertebereich** | Fest definiert, üblicherweise [0, 1] oder [-1, 1] |
| **Verteilung** | Originalverteilung bleibt erhalten |
| **Ausreißer-Empfindlichkeit** | ⚠️ Sehr hoch – ein einzelner Extremwert komprimiert alle anderen Werte |

### Rechenbeispiel

Gegeben: Werte [20, 40, 60, 80, 100]

- $x_{min} = 20$
- $x_{max} = 100$

Für $x = 60$:

$$x_{norm} = \frac{60 - 20}{100 - 20} = \frac{40}{80} = 0.5$$

Ergebnis: [0.0, 0.25, 0.5, 0.75, 1.0]

---

## Standardisierung (Z-Score-Normalisierung)

Die Standardisierung transformiert die Daten so, dass sie einen Mittelwert von 0 und eine Standardabweichung von 1 haben.

### Formel

$$x_{std} = \frac{x - \mu}{\sigma}$$

Dabei ist:
- $x$ der ursprüngliche Wert
- $\mu$ der Mittelwert des Features
- $\sigma$ die Standardabweichung des Features

### Eigenschaften

| Aspekt | Beschreibung |
|--------|--------------|
| **Wertebereich** | Unbegrenzt, zentriert um 0 |
| **Verteilung** | Mittelwert = 0, Standardabweichung = 1 |
| **Ausreißer-Empfindlichkeit** | Moderater – Ausreißer beeinflussen μ und σ, aber weniger drastisch |

### Rechenbeispiel

Gegeben: Werte [20, 40, 60, 80, 100]

- $\mu = \frac{20 + 40 + 60 + 80 + 100}{5} = 60$
- $\sigma = \sqrt{\frac{(20-60)^2 + (40-60)^2 + (60-60)^2 + (80-60)^2 + (100-60)^2}{5}} \approx 28.28$

Für $x = 60$:

$$x_{std} = \frac{60 - 60}{28.28} = 0$$

Ergebnis: [-1.41, -0.71, 0, 0.71, 1.41]

---

## Vergleich: Normalisierung vs. Standardisierung

```mermaid
flowchart TD
    A[Welche Skalierung wählen?] --> B{Sind Ausreißer<br/>vorhanden?}
    
    B -->|Ja, viele| C[Standardisierung<br/>bevorzugen]
    B -->|Nein/Wenige| D{Benötigt der<br/>Algorithmus einen<br/>festen Wertebereich?}
    
    D -->|Ja| E[Normalisierung<br/>z.B. für Neuronale Netze<br/>mit Sigmoid]
    D -->|Nein| F{Ist die Verteilung<br/>annähernd normal?}
    
    F -->|Ja| G[Standardisierung<br/>empfohlen]
    F -->|Nein| H[Normalisierung<br/>oder Standardisierung<br/>beide möglich]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    class E metric;
```

### Übersichtstabelle

| Kriterium | Normalisierung (Min-Max) | Standardisierung (Z-Score) |
|-----------|--------------------------|----------------------------|
| **Formel** | $\frac{x - min}{max - min}$ | $\frac{x - \mu}{\sigma}$ |
| **Wertebereich** | [0, 1] oder definierter Bereich | Unbegrenzt, zentriert um 0 |
| **Ausreißer-Robustheit** | ❌ Gering | ✅ Besser |
| **Interpretierbarkeit** | ✅ Einfach (0-100%) | ⚠️ Erfordert Statistik-Verständnis |
| **Originalverteilung** | Bleibt erhalten | Wird zu Standardnormalverteilung |

### Typische Anwendungsfälle

| Methode | Empfohlene Algorithmen | Begründung |
|---------|------------------------|------------|
| **Normalisierung** | k-NN, k-Means, Neuronale Netze (mit Sigmoid/Tanh) | Fester Wertebereich, distanzbasierte Berechnungen |
| **Standardisierung** | Lineare/Logistische Regression, SVM, PCA, Neuronale Netze (allgemein) | Robuster bei Ausreißern, einheitliche Feature-Skalierung |

---

## Wann welche Methode verwenden?

### Standardisierung bevorzugen, wenn:

1. **Ausreißer vorhanden sind** – Ein einzelner Extremwert verzerrt bei Min-Max-Skalierung alle anderen Werte
2. **Lineare Modelle verwendet werden** – Regression, SVM profitieren von standardisierten Features
3. **Die Verteilung annähernd normal ist** – Standardisierung nutzt die Eigenschaften der Normalverteilung
4. **Unklar ist, welche Methode besser ist** – Standardisierung ist die sichere Wahl

### Normalisierung bevorzugen, wenn:

1. **Keine oder wenige Ausreißer vorhanden sind** – Die Daten sind sauber
2. **Ein fester Wertebereich benötigt wird** – z.B. Pixelwerte (0-255) → (0-1)
3. **Neuronale Netze mit bestimmten Aktivierungsfunktionen** – Sigmoid, Tanh erwarten Eingaben in bestimmten Bereichen
4. **Die Originalverteilung erhalten bleiben soll** – Nur die Skala ändert sich

---

## Das Ausreißer-Problem

Ausreißer beeinflussen Normalisierung und Standardisierung unterschiedlich stark: 

Bei der Normalisierung werden durch den Ausreißer alle anderen Werte auf einen winzigen Bereich komprimiert. Die Standardisierung ist robuster, da sie auf Mittelwert und Standardabweichung basiert.

---

## Robuste Skalierung

Für Daten mit starken Ausreißern bietet scikit-learn den `RobustScaler`, der Median und Interquartilsabstand statt Mittelwert und Standardabweichung verwendet.

---

## Welche Algorithmen benötigen Skalierung?

```mermaid
flowchart LR
    subgraph need[Skalierung erforderlich]
        A1[k-NN]
        A2[k-Means]
        A3[SVM]
        A4[Lineare Regression]
        A5[Logistische Regression]
        A6[Neuronale Netze]
        A7[PCA]
        A8[Gradient Descent<br/>basierte Algorithmen]
    end
    
    subgraph noneed[Skalierung nicht erforderlich]
        B1[Decision Tree]
        B2[Random Forest]
        B3[Gradient Boosting<br/>XGBoost, LightGBM]
        B4[Naive Bayes]
    end

    style need fill:#f8fafc,stroke:#d97706,stroke-width:2px
    style noneed fill:#f8fafc,stroke:#0284c7,stroke-width:2px

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
```

### Erklärung

**Skalierung erforderlich:**
- **Distanzbasierte Algorithmen** (k-NN, k-Means): Berechnen Abstände zwischen Datenpunkten
- **Gradientenbasierte Optimierung**: Konvergenz hängt von der Skalierung ab
- **Regularisierte Modelle**: Bestrafen große Koeffizienten – unskalierte Features werden unfair behandelt

**Skalierung nicht erforderlich:**
- **Baumbasierte Algorithmen**: Splitpunkte werden pro Feature unabhängig berechnet
- **Naive Bayes**: Basiert auf Wahrscheinlichkeiten, nicht auf Abständen

## Best Practices

### Checkliste für die Skalierung

- [ ] **Datenanalyse durchführen** – Verteilung und Ausreißer prüfen
- [ ] **Methode wählen** – Standardisierung als Default, Normalisierung bei spezifischen Anforderungen
- [ ] Neben den numerischen auch **ordinal-kodierte Spalten** skalieren 
- [ ] **Nur Trainingsdaten für fit verwenden** – Data Leakage vermeiden
- [ ] **Pipeline nutzen** – Automatisch korrekte Anwendung auf Train/Test
- [ ] **Scaler speichern** – Für die Anwendung auf neue Daten im Deployment
- [ ] **Rücktransformation ermöglichen** – Ergebnisse interpretierbar halten

### Häufige Fehler vermeiden

| Fehler | Problem | Lösung |
|--------|---------|--------|
| Skalierung vor Train-Test-Split | Data Leakage | Pipeline verwenden |
| Testdaten mit eigenem fit_transform | Inkonsistente Skalierung | Nur transform auf Testdaten |
| Baumbasierte Modelle skalieren | Unnötiger Aufwand | Algorithmus-Anforderungen prüfen |
| Kategorische Daten skalieren | Sinnlose Transformation | Nur numerische Features skalieren |

> [!NOTE] Kernbotschaft: <br>
> Viele Verfahren reagieren empfindlich auf unterschiedliche Größenordnungen der Merkmale. Oft eignet sich die Standardisierung. Wenn die Daten keine Ausreißer enthalten und ein fester Wertebereich gewünscht ist, bietet sich die Normalisierung an. Der Skalierer lernt seine Parameter nur aus den Trainingsdaten (fit). Mit diesen Parametern transformiert er anschließend alle Datensätze (transform).

## Abgrenzung zu verwandten Dokumenten

| Thema                                                               | Abgrenzung                                                                                                             |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [Outlier-Behandlung](./outlier.html)                                | Outliers verfälschen Skalierungsergebnisse; RobustScaler verringert diesen Einfluss — Behandlungsreihenfolge beachten |
| [Kodierung kategorialer Daten](./kodierung_kategorialer_daten.html) | Skalierung normalisiert numerische Features; Kodierung konvertiert kategoriale in numerische Merkmale                  |
| [Prepare nach Modell](./prepare_nach_modell.html)                   | Zeigt, bei welchen Kursalgorithmen Skalierung notwendig, kritisch oder meist überflüssig ist                           |
| [Modellauswahl](../modeling/modellauswahl.html)                     | Skalierungsbedarf ist algorithmusabhängig: k-NN und SVM benötigen sie; Entscheidungsbäume nicht                        |

---

**Version:** 1.2<br>
**Stand:** Dezember 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
