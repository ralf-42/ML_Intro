---
layout: default
title: Ensemble-Methoden
parent: Modelle auswählen
grand_parent: Konzepte
nav_order: 11
description: Ensemble-Learning kombiniert mehrere Modelle zu leistungsfähigeren Vorhersagesystemen durch Bagging, Boosting und Stacking
has_toc: true
---

# Ensemble-Methoden
{: .no_toc }

> **Ensemble-Learning kombiniert mehrere Machine-Learning-Modelle, um bessere Vorhersagen zu erzielen als einzelne Modelle.**<br>
> Die wichtigsten Strategien sind Bagging (parallele, homogene Modelle), Boosting (sequentielle, homogene Modelle) und Stacking (parallele, heterogene Modelle).

---

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Übersicht der Ensemble-Strategien

Ensemble-Methoden nutzen die "Weisheit der Vielen" – die Kombination mehrerer Modelle führt oft zu besseren und robusteren Ergebnissen als jedes einzelne Modell.

```mermaid
flowchart TD
    subgraph Ensemble["Ensemble-Methoden"]
        direction TB
        
        subgraph Bagging["Bagging"]
            B1["Homogene Modelle"]
            B2["Paralleles Training"]
        end
        
        subgraph Boosting["Boosting"]
            BO1["Homogene Modelle"]
            BO2["Sequentielles Training"]
        end
        
        subgraph Stacking["Stacking"]
            S1["Heterogene Modelle"]
            S2["Paralleles Training"]
            S3["Voting"]
            S4["Meta-Learning"]
        end
    end

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
```

| Strategie | Modelltyp | Training | Beispiele |
|-----------|-----------|----------|-----------|
| **Bagging** | Homogen | Parallel | Random Forest |
| **Boosting** | Homogen | Sequentiell | XGBoost, AdaBoost |
| **Stacking** | Heterogen | Parallel | Voting, Meta-Learning |

---

## Bagging (Bootstrap Aggregating)

Beim **Bagging** werden mehrere gleichartige Modelle parallel trainiert und deren Vorhersagen kombiniert. Der Name steht für "Bootstrap Aggregating".

### Funktionsweise

```mermaid
flowchart LR
    D[("Originaldaten")] -- Resampling --> S1["Stichprobe 1"]
    D --> S2["Stichprobe 2"]
    D --> S3["Stichprobe 3"]
    D -.-> SN["..."]

    S1 --> M1["Modell 1"]
    S2 --> M2["Modell 2"]
    S3 --> M3["Modell 3"]
    SN -.-> MN["Modell N"]

    M1 --> A["Aggregation<br/>(Voting/Averaging)"]
    M2 --> A
    M3 --> A
    MN --> A

    A --> P["Finale Vorhersage"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    class A metric;
    class P output;
```

**Die drei Schritte des Bagging:**

1. **Bootstrap-Sampling:** Es werden zufällige Stichproben aus den Daten gezogen (mit Zurücklegen)
2. **Paralleles Training:** Jedes Modell wird unabhängig auf seiner Stichprobe trainiert
3. **Aggregation:** Die Vorhersagen werden kombiniert:
   - **Klassifikation:** Mehrheitsentscheidung (Voting)
   - **Regression:** Mittelwert oder Median

> **Vorteile**
>
> - Reduziert Overfitting durch Varianzreduktion
> - Modelle können parallel trainiert werden
> - Robust gegenüber Ausreißern in einzelnen Stichproben

---

## Random Forest

**Random Forest** ist die bekannteste Bagging-Methode und besteht aus einem Ensemble von Entscheidungsbäumen.

### Besonderheiten

Random Forest erweitert das klassische Bagging um eine zusätzliche Zufallskomponente:

```mermaid
flowchart TD
    subgraph RF["Random Forest Prinzip"]
        D[("Datensatz")] --> B1["Bootstrap 1"]
        D --> B2["Bootstrap 2"]
        D --> BN["Bootstrap N"]

        B1 --> T1["Baum 1<br/>(Sub-Features)"]
        B2 --> T2["Baum 2<br/>(Sub-Features)"]
        BN --> TN["Baum N<br/>(Sub-Features)"]

        T1 & T2 & TN --> AGG["Aggregation<br/>(Voting / Mean)"]
        
        AGG --> FINAL["Finale Vorhersage"]
    end

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    class AGG metric;
    class D,FINAL output;
```

**Was Random Forest "zufällig" macht:**

| Komponente | Zufälligkeit |
|------------|--------------|
| **Datensätze** | Jeder Baum erhält eine andere Bootstrap-Stichprobe |
| **Features** | An jedem Knoten wird nur eine zufällige Teilmenge der Features für den Split betrachtet |
| **Splits** | Die Auswahl des besten Splits erfolgt nur aus den zufällig gewählten Features |

### Vorteile von Random Forest

- Kann sowohl für **Klassifikation** als auch **Regression** verwendet werden
- Funktioniert mit **kategorialen und numerischen** Features
- Liefert automatisch **Feature Importance**
- Robust gegenüber **Overfitting**
- Benötigt wenig **Hyperparameter-Tuning**

---

## Boosting

Beim **Boosting** werden Modelle sequentiell trainiert, wobei jedes neue Modell versucht, die Fehler der vorherigen Modelle zu korrigieren.

### Funktionsweise

```mermaid
flowchart LR
    subgraph Seq["Sequentielles Lernen (Boosting)"]
        D[("Daten")] --> M1["Modell 1"]
        M1 --> E1["Fehler-Analyse"]
        E1 -->|"Fokus auf Fehler"| M2["Modell 2"]
        M2 --> E2["Fehler-Analyse"]
        E2 -->|"Fokus auf Fehler"| M3["Modell 3"]
        M3 -.-> MN["..."]
    end

    M1 & M2 & M3 & MN --> K["Gewichtete<br/>Kombination"]
    K --> P["Finale Vorhersage"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    class K metric;
    class P output;
```

**Das Boosting-Prinzip:**

1. **Erstes Modell** macht erste Vorhersagen (oft noch ungenau)
2. **Fehleranalyse:** Falsch klassifizierte Datenpunkte werden identifiziert
3. **Gewichtung:** Schwer zu klassifizierende Muster erhalten höhere Gewichte
4. **Nächstes Modell** fokussiert sich auf die schwierigen Fälle
5. **Finale Vorhersage** kombiniert alle Modellbeiträge

> **Kernidee**
>
> Muster, die noch nicht gut klassifiziert werden, bekommen im nächsten Durchlauf ein **höheres Gewicht**. Bereits erkannte Muster bekommen ein **geringeres Gewicht**. So spezialisiert sich jedes neue Modell auf die verbleibenden Fehler.

### Vergleich: Bagging vs. Boosting

| Aspekt | Bagging | Boosting |
|--------|---------|----------|
| **Training** | Parallel | Sequentiell |
| **Fokus** | Varianzreduktion | Bias-Reduktion |
| **Fehlerbehandlung** | Gleichmäßig | Gewichtet (schwierige Fälle) |
| **Overfitting-Risiko** | Geringer | Höher (aber kontrollierbar) |
| **Rechenzeit** | Parallelisierbar | Nicht parallelisierbar |

---

## Zusammenfassung

```mermaid
mindmap
  root((Ensemble))
    Bagging
      Parallel
      Bootstrap-Samples
      Random Forest
      Varianzreduktion
    Boosting
      Sequentiell
      Fehlergewichtung
      XGBoost
      Bias-Reduktion
    Stacking
      Heterogen
      Voting
      Meta-Learning
```

**Die wichtigsten Erkenntnisse:**

- **Ensemble-Methoden** kombinieren mehrere Modelle für bessere Vorhersagen
- **Bagging** (z.B. Random Forest) reduziert Varianz durch parallele, unabhängige Modelle
- **Boosting** (z.B. XGBoost) reduziert Bias durch sequentielles Lernen aus Fehlern
- **Stacking** kombiniert verschiedenartige Modelle durch Voting oder Meta-Learning
- Die Wahl der Methode hängt vom Problem und den verfügbaren Ressourcen ab
## Abgrenzung zu verwandten Dokumenten

| Thema | Abgrenzung |
|-------|------------|
| [Random Forest](./random-forest.html) | Random Forest ist eine konkrete Bagging-Implementierung; Ensemble-Methoden beschreiben alle Kombinationsstrategien |
| [XGBoost](./xgboost.html) | Ensemble-Methoden präsentieren Strategien übergreifend; XGBoost spezialisiert die Boosting-Strategie |
| [Stacking](./stacking.html) | Bagging und Boosting kombinieren identische Modelltypen; Stacking kombiniert verschiedenartige Modelle |

---

**Version:** 1.0<br>
**Stand:** Januar 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
