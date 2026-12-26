---
layout: default
title: Neuronale Netze
parent: Modelle auswählen
grand_parent: Konzepte
nav_order: 9
description: "Grundlagen künstlicher neuronaler Netze: Architektur, Aktivierungsfunktionen, Training und Loss Functions"
has_toc: true
---

# Neuronale Netze
{: .no_toc }

> **Künstliche neuronale Netze (KNN) sind dem biologischen Nervensystem nachempfundene Modelle, die komplexe nichtlineare Zusammenhänge zwischen Ein- und Ausgaben lernen können. Sie bilden das Fundament moderner Deep-Learning-Systeme.**

---

**Ausprobieren**

- [Training eines neuronalen Netzes]({{ '/visualisierungen/nn_training_neu/' | relative_url }}) – Wie verändert sich das Gewicht einer Verbindung in einem Trainingsschritt nach der Rückwärtsrechnung?

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Überblick

Künstliche neuronale Netze (englisch: Artificial Neural Networks, ANN) sind Netze aus künstlichen Neuronen, die nach dem biologischen Vorbild des Nervensystems modelliert sind. Man kann neuronale Netze für unterschiedliche Lernstrategien einsetzen.

```mermaid
flowchart LR
    subgraph Input["Eingabeschicht"]
        I1["Input 1"]
        I2["Input 2"]
        I3["Input n"]
    end
    
    subgraph Hidden["Verborgene Schicht(en)"]
        H1((("N")))
        H2((("N")))
        H3((("N")))
        H4((("N")))
    end
    
    subgraph Output["Ausgabeschicht"]
        O1["Output"]
    end
    
    I1 --> H1 & H2
    I2 --> H1 & H2 & H3 & H4
    I3 --> H3 & H4
    
    H1 --> O1
    H2 --> O1
    H3 --> O1
    H4 --> O1

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    class H1,H2,H3,H4 metric;
    class O1 output;
```

### Grundlegende Bestandteile

Ein neuronales Netz besteht aus:

| Komponente            | Beschreibung                        | Funktion                                        |
| --------------------- | ----------------------------------- | ----------------------------------------------- |
| **Neuronen/Knoten**   | Grundbausteine des Netzwerks        | Verarbeiten Eingaben und erzeugen Ausgaben      |
| **Verbindungen**      | Gewichtete Kanten zwischen Neuronen | Übertragen Signale mit unterschiedlicher Stärke |
| **Schichten (Layer)** | Gruppierte Neuronen                 | Input → Hidden → Output                         |

---

## Aufbau eines Neuronalen Netzes

Ein künstliches Neuron kann durch vier Basiselemente beschrieben werden:

```mermaid
flowchart LR
    subgraph Eingaben["<b>Eingaben"]
        X1["x₁"]
        X2["x₂"]
        X3["x₃"]
    end
    
    subgraph Gewichte["<b>Gewichte & Bias"]
        W1["w₁"]
        W2["w₂"]
        W3["w₃"]
        B["Bias b"]
    end
    
    subgraph Verarbeitung["<b>Neuron"]
        SUM["Σ<br/>Übertragungsfunktion"]
        ACT["f(x)<br/>Aktivierungsfunktion"]
    end
    
    Y["y<br/><b>Ausgabe"]
    
    X1 --> W1 --> SUM
    X2 --> W2 --> SUM
    X3 --> W3 --> SUM
    B --> SUM
    SUM --> ACT --> Y

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    class ACT metric;
    class Y output;
```

### Die vier Grundelemente

| Element | Beschreibung | Mathematisch |
|---------|--------------|--------------|
| **Gewichtung (Weights)** | Jeder Eingang erhält ein Gewicht, das den Einfluss der Eingabe bestimmt | w₁, w₂, ..., wₙ |
| **Bias** | Konstante additive Komponente, die den Schwellenwert verschiebt | b |
| **Übertragungsfunktion** | Berechnet die gewichtete Summe aller Eingaben | z = Σ(wᵢ · xᵢ) + b |
| **Aktivierungsfunktion** | Transformiert die Summe in die Ausgabe | y = f(z) |

---

## Aktivierungsfunktionen

Die Aktivierungsfunktion bestimmt den möglichen Wertebereich der Ausgabe eines Neurons. Ohne Aktivierungsfunktionen wäre ein tiefes Netzwerk mathematisch äquivalent zu einem einfachen linearen Modell.

```mermaid
flowchart TD
    subgraph Aktivierungsfunktionen["<b>Aktivierungsfunktionen"]
        direction TB
        
        subgraph Linear["Linear (Identity)"]
            L["f(x) = x<br/>Wertebereich: (-∞, ∞)"]
        end
        
        subgraph Sigmoid["Sigmoid"]
            S["f(x) = 1/(1+e⁻ˣ)<br/>Wertebereich: (0, 1)"]
        end
        
        subgraph Tanh["Tanh"]
            T["f(x) = tanh(x)<br/>Wertebereich: (-1, 1)"]
        end
        
        subgraph ReLU["ReLU"]
            R["f(x) = max(0, x)<br/>Wertebereich: (0, ∞)"]
        end
    end

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class T output;
    class S stop;
```

### Übersicht der wichtigsten Aktivierungsfunktionen

| Funktion | Formel | Wertebereich | Typischer Einsatz |
|----------|--------|--------------|-------------------|
| **Linear (Identity)** | f(x) = x | (-∞, ∞) | Output-Layer bei Regression |
| **Sigmoid** | f(x) = 1/(1+e⁻ˣ) | (0, 1) | Binäre Klassifikation (Output) |
| **Tanh** | f(x) = tanh(x) | (-1, 1) | Hidden Layers, RNNs |
| **ReLU** | f(x) = max(0, x) | [0, ∞) | Hidden Layers (Standard) |
| **Softmax** | f(xᵢ) = eˣⁱ/Σeˣʲ | (0, 1), Summe = 1 | Multi-Class Klassifikation (Output) |

### Wann welche Aktivierungsfunktion?

```mermaid
flowchart TD
    START["Welche Aktivierungsfunktion?"]
    
    LAYER{"Welche Schicht?"}
    
    START --> LAYER
    
    LAYER -->|Hidden Layer| HIDDEN["ReLU<br/>(oder Leaky ReLU, SELU)"]
    LAYER -->|Output Layer| OUTPUT{"Aufgabe?"}
    
    OUTPUT -->|Regression| REG["Linear"]
    OUTPUT -->|Binäre Klassifikation| BIN["Sigmoid"]
    OUTPUT -->|Multi-Class| MULTI["Softmax"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class MULTI metric;
    class BIN stop;
```

---

## Training: Forward und Backward Pass

Das Training eines neuronalen Netzes erfolgt in zwei Phasen, die iterativ wiederholt werden:

```mermaid
flowchart LR
    subgraph Forward["Forward Pass"]
        direction TB
        DATA["Trainingsdaten"] --> NN["Neuronales Netz"]
        NN --> PRED["Vorhersage ŷ"]
    end
    
    subgraph Loss["Loss-Berechnung"]
        PRED --> LOSS["Loss/Error<br/>L(y, ŷ)"]
        ACTUAL["Tatsächlicher Wert y"] --> LOSS
    end
    
    subgraph Backward["Backward Pass"]
        LOSS --> GRAD["Gradienten<br/>berechnen"]
        GRAD --> UPDATE["Gewichte<br/>aktualisieren"]
        UPDATE --> NN
    end

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class PRED metric;
    class UPDATE output;
    class LOSS stop;
```

### Der Trainingszyklus

1. **Forward Pass**: Eingabedaten werden durch das Netz propagiert → Vorhersage
2. **Loss-Berechnung**: Abweichung zwischen Vorhersage und tatsächlichem Wert
3. **Backward Pass**: Gradienten werden rückwärts durch das Netz berechnet
4. **Update**: Gewichte werden angepasst, um den Loss zu minimieren

<br>

---

## Initialisierung der Gewichte

Die Wahl der initialen Gewichte hat großen Einfluss auf das Training. Schlechte Initialisierung kann zu langsamer Konvergenz oder gar keinem Lernen führen.

### Probleme bei falscher Initialisierung

| Problem | Ursache | Konsequenz |
|---------|---------|------------|
| **Nullgewichte** | Alle Gewichte = 0 | Neuronen bleiben inaktiv |
| **Zu große Werte** | Gewichte >> 1 | Sättigung der Aktivierungsfunktion |
| **Symmetrische Gewichte** | Alle Gewichte identisch | Neuronen lernen dasselbe |

### Moderne Initialisierungsmethoden

```mermaid
flowchart TD
    INIT["Gewichts-Initialisierung"]
    
    INIT --> XAVIER["Xavier/Glorot<br/>Varianz = 2/(n_in + n_out)"]
    INIT --> HE["He-Initialisierung<br/>Varianz = 2/n_in"]
    
    XAVIER --> |"Sigmoid, Tanh"| SIGMOID_NET["Für Sigmoid/Tanh-Netze"]
    HE --> |"ReLU"| RELU_NET["Für ReLU-Netze"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    class XAVIER output;
```

---

## Loss Functions

Die Loss-Funktion (Verlustfunktion) quantifiziert, wie weit die Vorhersagen des Modells von den tatsächlichen Werten abweichen. Sie ist das Optimierungsziel beim Training.

### Übersicht: Aufgabe → Loss Function

| Aufgabe | Loss Function | Beschreibung |
|---------|---------------|--------------|
| **Regression** | MSE (Mean Squared Error) | Mittlerer quadratischer Fehler |
| **Regression** | MAE (Mean Absolute Error) | Mittlerer absoluter Fehler |
| **Binäre Klassifikation** | Binary Cross-Entropy | Logarithmischer Verlust für 2 Klassen |
| **Multi-Class Klassifikation** | Categorical Cross-Entropy | Logarithmischer Verlust für n Klassen |

### Empfohlene Kombinationen für Supervised Learning

<br>

<img src="https://raw.githubusercontent.com/ralf-42/ML_Intro/main/07_image/activation_loss_function.png" class="logo" width="750"/>

---

## Kombinationen für Unsupervised Learning

Neuronale Netze werden auch im unüberwachten Lernen eingesetzt:

| Use Case | Hidden Aktivierung | Output Aktivierung | Loss Function |
|----------|-------------------|-------------------|---------------|
| **Clustering** | ReLU, Leaky ReLU | Softmax | KL-Divergenz, Cosine Similarity |
| **Anomalieerkennung** | ReLU, Tanh, Sigmoid | Sigmoid | MSE, Binary Cross-Entropy |
| **Dimensionsreduktion** | ReLU, Leaky ReLU, Tanh | Linear, Sigmoid | MSE |
| **Generative Modelle (GAN)** | Leaky ReLU, SELU | Tanh (Generator), Sigmoid (Discriminator) | Binary Cross-Entropy |

---

## Best Practices

### Checkliste für neuronale Netze

- [ ] **Daten normalisieren**: StandardScaler oder MinMaxScaler verwenden
- [ ] **Passende Architektur**: Klein starten und bei Bedarf erweitern
- [ ] **ReLU in Hidden Layers**: Standard-Wahl für die meisten Aufgaben
- [ ] **Passende Output-Aktivierung**: Sigmoid (binär), Softmax (multi-class), Linear (Regression)
- [ ] **Passende Loss-Funktion**: Muss zur Aufgabe passen
- [ ] **Gewichtsinitialisierung**: He für ReLU, Xavier für Sigmoid/Tanh

### Häufige Fehler vermeiden

| Fehler | Problem | Lösung |
|--------|---------|--------|
| Sigmoid in allen Hidden Layers | Vanishing Gradients | ReLU verwenden |
| Softmax für binäre Klassifikation | Unnötige Komplexität | Sigmoid verwenden |
| Linear-Aktivierung in Hidden Layers | Keine Nichtlinearität | ReLU, Tanh verwenden |
| Falsche Loss-Funktion | Training konvergiert nicht | Loss an Aufgabe anpassen |
| Zu große Lernrate | Training instabil | Lernrate reduzieren |

## Abgrenzung zu verwandten Dokumenten

| Thema                                                         | Abgrenzung                                                                                                             |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [Lineare Regression](./regression.html)                       | Neuronale Netze lernen nichtlineare Funktionen durch mehrere Schichten; Regression modelliert nur lineare Beziehungen  |
| [Modellauswahl](./modellauswahl.html)                         | Neuronale Netze sind eine Modellklasse; Modellauswahl entscheidet, wann NN sinnvoll ist — z.B. bei großen Datenmengen  |
| [Spezielle Neuronale Netze](./spezielle-neuronale-netze.html) | Dieses Dokument behandelt Grundlagen (MLP, Aktivierung, Training); spezialisierte Architekturen (CNN, RNN) folgen dort |

---

**Version:** 1.2<br>
**Stand:** Dezember 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
