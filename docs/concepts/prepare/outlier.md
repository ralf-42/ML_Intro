---
layout: default
title: Outlier
parent: Daten vorbereiten
grand_parent: Konzepte
nav_order: 6
description: Outlier - Ausreißer erkennen und behandeln mit Z-Score, IQR und Isolation Forest
has_toc: true
---

# Outlier – Ausreißer erkennen und behandeln
{: .no_toc }

> **Identifikation und Behandlung von Ausreißern in Datensätzen**<br>
> Z-Score, IQR, Isolation Forest - Capping, Winsorizing und robuste Methoden

---

**Ausprobieren**

- [Einfluss einzelner Punkte]({{ '/visualisierungen/outlier/' | relative_url }}) – Wie verändert ein weit außen liegender Punkt die Steigung der Regressionsgeraden?

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Überblick

Ein Ausreißer (Outlier) ist ein Datenpunkt, dessen Ausprägung stark von der Norm abweicht. Ausreißer können die Ergebnisse von Analysen und Machine-Learning-Modellen erheblich verzerren. Die korrekte Identifikation und Behandlung von Ausreißern ist daher ein wichtiger Schritt in der Datenvorverarbeitung.

## Methoden zur Identifikation

```mermaid
flowchart TB
    subgraph methoden["<b>Identifikationsmethoden"]
        direction LR

        subgraph wissen["<b>Wissensbasiert"]
            domain["<b>Domänenwissen</b><br/>Fachexperten definieren<br/>plausible Bereiche"]
            rules["<b>Geschäftsregeln</b><br/>Vordefinierte Grenzen<br/>und Constraints"]
        end

        subgraph statistik["<b>Statistikbasiert"]
            zscore["<b>Z-Score</b><br/>Standardabweichungen<br/>vom Mittelwert"]
            iqr["<b>IQR-Methode</b><br/>Interquartilsabstand"]
            percentile["<b>Perzentile</b><br/>Extreme Quantile"]
        end

        subgraph ml["<b>ML-basiert"]
            iforest["<b>Isolation Forest</b><br/>Baum-Ensemble zur<br/>Anomalieerkennung"]
            dbscan["<b>DBSCAN</b><br/>Dichtebasiertes Clustering<br/>mit Ausreißer-Erkennung"]
            lof["<b>Local Outlier Factor</b><br/>Lokale Dichte-<br/>abweichungen"]
        end
    end

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
```

## Entscheidungsbaum zur Behandlung

```mermaid
flowchart TD
    start([Ausreißer erkannt]) --> analyse["Ursache analysieren"]

    analyse --> ursache{Ursache?}

    ursache -->|"Datenfehler"| korrigieren{"Korrektur<br/>möglich?"}
    ursache -->|"Echter Wert"| wichtig{"Fachlich<br/>wichtig?"}
    ursache -->|"Unklar"| vorsicht["Vorsichtiger<br/>Umgang"]

    korrigieren -->|"Ja"| fix["Wert korrigieren"]
    korrigieren -->|"Nein"| remove["Datenpunkt<br/>entfernen ❌"]

    wichtig -->|"Ja"| behalten["Behalten ✓<br/>Evtl. robust Modell"]
    wichtig -->|"Nein"| transform{"Transformation<br/>sinnvoll?"}

    transform -->|"Ja"| trans_methods["Capping / Winsorizing<br/>Log-Transformation"]
    transform -->|"Nein"| remove

    vorsicht --> robust["Robuste Methoden<br/>verwenden"]
    vorsicht --> sensitivity["Sensitivitätsanalyse<br/>mit/ohne Ausreißer"]

    fix --> ende([Ende])
    remove --> ende
    behalten --> ende
    trans_methods --> ende
    robust --> ende
    sensitivity --> ende

classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
class ende,behalten output;
class remove stop;
```

## Statistische Methoden

### Z-Score Methode

Der **Z-Score** (Standardwert) zeigt, **wie weit ein Wert vom Durchschnitt entfernt ist** – gemessen in **Standardabweichungen**.

- **x**: betrachteter Wert
- **μ (mu)**: Durchschnitt
- **σ (sigma)**: Standardabweichung

**Interpretation:**

- **z = 0** → genau im Durchschnitt
- **z = 1** → 1 Standardabweichung über dem Durchschnitt
- **z = -2** → 2 Standardabweichungen darunter

```mermaid
flowchart LR
    subgraph zscore["<b>Z-Score Methode"]
        direction TB
        formel["Z = (x - μ) / σ"]
        regel["Typische Regel:<br/>|Z| > 3 → Ausreißer"]
    end

    formel --> annahme["⚠️ Annahme:<br/>Normalverteilung"]
    regel --> vorteil["✅ Einfach<br/>✅ Interpretierbar"]
    regel --> nachteil["❌ Sensitiv bei<br/>nicht-normalverteilten Daten"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class formel,regel input;
    class annahme,vorteil,nachteil output;
```

### IQR-Methode

Die **IQR-Methode** (Interquartilsabstand) wird genutzt, um **Ausreißer zu erkennen**.

**Schritte:**

1. Bestimme die Quartile:
    - **Q1** = unteres Quartil (25 %)
    - **Q3** = oberes Quartil (75 %)
2. Berechne den Abstand:
    - **IQR = Q3 − Q1**
3. Definiere Grenzen:
    - Untere **Grenze:** **Q1 − 1,5 · IQR**
    - Obere **Grenze:** **Q3 + 1,5 · IQR**

**Interpretation:**

- Werte **außerhalb dieser Grenzen** gelten als **Ausreißer**.

```mermaid
flowchart TB
    subgraph iqr["<b>IQR-Methode"]
        direction TB
        calc["IQR = Q3 - Q1"]
        lower["<b>Untere **Grenze:**<br/>Q1 - 1.5 × IQR"]
        upper["<b>Obere **Grenze:**<br/>Q3 + 1.5 × IQR"]
    end

    calc --> lower
    calc --> upper

    lower --> outlier_check{"Wert außerhalb<br/>der Grenzen?"}
    upper --> outlier_check

    outlier_check -->|"Ja"| is_outlier["→ Ausreißer"]
    outlier_check -->|"Nein"| normal["→ Normaler Wert"]

classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
class normal output;
class is_outlier stop;
```

## Behandlungsstrategien

```mermaid
flowchart TB
    subgraph strategien["<b>Behandlungsstrategien"]
        direction LR

        subgraph entfernen["Entfernen"]
            delete["<b>Löschen</b><br/>Zeilen mit Ausreißern<br/>aus Datensatz entfernen"]
        end

        subgraph anpassen["<b>Anpassen"]
            cap["<b>Capping</b><br/>Auf Grenzwert<br/>begrenzen"]
            winsor["<b>Winsorizing</b><br/>Auf Perzentil-<br/>werte setzen"]
            transform["<b>Transformation</b><br/>Log, Wurzel,<br/>Box-Cox"]
        end

        subgraph robust["<b>Robuste Methoden"]
            median_model["<b>Median statt Mean</b><br/>Robuste Statistiken"]
            robust_algo["<b>Robuste Algorithmen</b><br/>RANSAC, Huber"]
            ensemble["<b>Ensemble</b><br/>Ausreißer-resistente<br/>Modelle"]
        end

        subgraph behalten["<b>Behalten"]
            keep["<b>Unverändert lassen</b><br/>Wenn fachlich<br/>relevant"]
            flag["<b>Markieren</b><br/>Als Feature für<br/>das Modell"]
        end
    end

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
```

## Visualisierung zur Erkennung

```mermaid
flowchart LR
    subgraph viz["<b>Visualisierungsmethoden"]
        direction TB
        boxplot["<b>Boxplot</b><br/>Quartile und Ausreißer<br/>auf einen Blick"]
        scatter["<b>Scatterplot</b><br/>Multivariate<br/>Ausreißer erkennen"]
        histogram["<b>Histogramm</b><br/>Verteilung und<br/>extreme Werte"]
        violin["<b>Violinplot</b><br/>Verteilung mit<br/>Dichtedarstellung"]
    end

    boxplot --> bp_use["Schnelle univariate<br/>Analyse"]
    scatter --> sc_use["Beziehungen zwischen<br/>Variablen"]
    histogram --> hist_use["Verteilungsform<br/>verstehen"]
    violin --> vio_use["Detaillierte<br/>Verteilungsanalyse"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class boxplot,scatter,histogram,violin input;
    class bp_use,sc_use,hist_use,vio_use output;
```

## Best Practices

| Empfehlung                | Beschreibung                                                       |
| ------------------------- | ------------------------------------------------------------------ |
| **Immer visualisieren**   | Boxplots und Scatterplots vor statistischen Tests                  |
| **Kontext verstehen**     | Fachexperten einbeziehen bei der Interpretation                    |
| **Dokumentieren**         | Welche Ausreißer wurden wie behandelt                              |
| **Mehrere Methoden**      | Verschiedene Erkennungsmethoden kombinieren                        |
| **Sensitivitätsanalyse**  | Modell mit und ohne Ausreißer vergleichen                          |
| **Vorsicht beim Löschen** | Nur echte Fehler entfernen, nicht unbequeme Werte                  |
| **Reihenfolge beachten**  | Ausreißer vor Missing Values behandeln (oder umgekehrt konsistent) |

## Auswirkungen auf ML-Modelle

```mermaid
flowchart TB
    outlier["Unbehandelte<br/>Ausreißer"]

    outlier --> linreg["<b>Lineare Regression</b><br/>Stark beeinflusst<br/>❌ Sehr sensitiv"]
    outlier --> tree["<b>Entscheidungsbäume</b><br/>Weniger beeinflusst<br/>✓ Relativ robust"]
    outlier --> knn["<b>KNN</b><br/>Distanz-sensitiv<br/>❌ Sensitiv"]
    outlier --> svm["<b>SVM</b><br/>Abhängig von Kernel<br/>⚠️ Mittel"]
    outlier --> nn["<b>Neuronale Netze</b><br/>Gradient-beeinflusst<br/>❌ Sensitiv"]
    outlier --> rf["<b>Random Forest</b><br/>Ensemble-Effekt<br/>✓ Robust"]

classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
class svm metric;
class tree,rf output;
class outlier,linreg,knn,nn stop;
```

## Scikit-learn Klassen

| Klasse               | Verwendung                                         |
| -------------------- | -------------------------------------------------- |
| `IsolationForest`    | Baum-Ensemble zur unüberwachten Anomalieerkennung  |
| `DBSCAN`             | Dichtebasiertes Clustering mit Ausreißer-Erkennung |
| `LocalOutlierFactor` | Dichtebasierte lokale Ausreißer                    |
| `EllipticEnvelope`   | Gaussian-basierte Ausreißer-Erkennung              |
| `OneClassSVM`        | SVM für Anomalie-Erkennung                         |

## Abgrenzung zu verwandten Dokumenten

| Thema | Abgrenzung |
|-------|------------|
| [Missing Values](./missing_values.html) | Outliers sind extreme Werte; Missing Values sind fehlende Eintraege — unterschiedliche Erkennungs- und Behandlungsstrategien |
| [Isolation Forest](../modeling/isolation-forest.html) | Isolation Forest ist ein konkretes ML-Verfahren zur Erkennung auffälliger Datenpunkte; Outlier beschreibt zusätzlich Ursachenanalyse und Behandlung |
| [Skalierung](./skalierung.html) | Outliers werden idealerweise vor der Skalierung behandelt; Skalierung transformiert den Wertebereich nach der Bereinigung |
| [Prepare nach Modell](./prepare_nach_modell.html) | Zeigt, bei welchen Kursalgorithmen Ausreißer kritisch sind und wo sie eher beobachtet statt entfernt werden |
| [Feature Engineering](./feature-engineering.html) | Outlier-Behandlung bereinigt Rohdaten; Feature Engineering transformiert bereinigte Daten in neue Merkmale |

---

**Version:** 1.2<br>
**Stand:** Dezember 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
