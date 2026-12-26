---
layout: default
title: Workflow-Design
parent: Grundlagen
grand_parent: Konzepte
nav_order: 3
description: Pipelines, ColumnTransformer und Best Practices für reproduzierbare ML-Workflows in scikit-learn
has_toc: true
---

# Workflow-Design
{: .no_toc }

> **Pipelines, ColumnTransformer und Best Practices für reproduzierbare ML-Workflows in scikit-learn**

---

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Anwendung von Modellen in scikit-learn

Scikit-learn ermöglicht unterschiedliche Ansätze zur Definition und Verwendung von Skalierungs- und Codierungsmodellen. Die zentrale Frage ist, ob man eine **Instanz** (konkrete Ausprägung) eines Skalierers oder Codierers explizit erstellt und speichert – oder die Transformation **direkt** auf den Daten anwendet.

### Vergleich der Ansätze

| Ansatz                   | Beispiel                                                  | Vorteile                                                                                               | Nachteile                                                                                              |
| ------------------------ | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------ |
| **Direkte Anwendung**    | `MinMaxScaler().fit_transform(data)`                      | Kürzerer, direkter Code; geeignet für einmalige Anwendungen                                            | Keine Wiederverwendung des Modells; erschwert Reproduzierbarkeit; keine inverse Transformation möglich |
| **Explizite Definition** | `scaler = MinMaxScaler()`<br>`scaler.fit_transform(data)` | Ermöglicht Wiederverwendung und Konsistenz; gute Reproduzierbarkeit; ermöglicht inverse Transformation | Mehr Codezeilen; leicht erhöhte Komplexität                                                            |

### Empfehlung

Für produktionsreife ML-Workflows sollte **immer die explizite Definition** verwendet werden. Dies ermöglicht:

- Konsistente Transformation von Trainings- und Testdaten
- Speicherung des Transformers für spätere Verwendung
- Inverse Transformation bei Bedarf
- Bessere Nachvollziehbarkeit und Debugging

> [!NOTE] Reproduzierbarkeit<br>
> Gespeicherte Transformer-Objekte sind Voraussetzung, um Training, Evaluation und Produktion konsistent zu halten.

```python
from sklearn.preprocessing import MinMaxScaler

# Explizite Definition (empfohlen)
scaler = MinMaxScaler()
data_train_scaled = scaler.fit_transform(data_train)
data_test_scaled = scaler.transform(data_test)  # Nur transform, nicht fit!

# Inverse Transformation möglich
data_original = scaler.inverse_transform(data_train_scaled)
```

---

## Daten direkt transformieren?

Bei der Entscheidung, ob Originaldaten überschrieben oder in separate Variablen transformiert werden sollen, spielen mehrere Faktoren eine Rolle:

### Datenerhaltung

Wenn die originalen Daten für spätere Analysen oder Vergleiche benötigt werden, ist es besser, eine separate Variable (z.B. `scaled_data`) zu erstellen. So bleiben die originalen Daten unverändert.

```python
# Originaldaten erhalten
data_scaled = scaler.fit_transform(data)

# vs. Originaldaten überschreiben (nicht empfohlen)
data = scaler.fit_transform(data)  # Original verloren!
```

### Speicherplatz

Bei sehr großen Datensätzen könnte die direkte Anwendung auf die Daten effizienter sein, da weniger Speicher verbraucht wird. Dabei gehen die Originaldaten jedoch verloren.

### Klarheit und Wartbarkeit

Die Verwendung separater Variablen macht den Code klarer und leichter wartbar, da deutlich wird, welche Daten bearbeitet wurden und welche nicht.

```python
# Klar und wartbar
data_train_imputed = imputer.fit_transform(data_train)
data_train_scaled = scaler.fit_transform(data_train_imputed)
data_train_encoded = encoder.fit_transform(data_train_scaled)
```

---

## Data Leakage

Data Leakage tritt auf, wenn Informationen von *außerhalb* des Trainingsdatensatzes verwendet werden, um das Modell zu erstellen. Diese zusätzlichen Informationen können zu **übermäßig optimistischen** oder sogar **völlig ungültigen** Vorhersagemodellen führen.

> [!WARNING] Kritischer Fehler<br>
> Leakage verfälscht Evaluationsergebnisse systematisch und führt häufig zu Fehlentscheidungen im produktiven Einsatz.

### Häufige Ursachen

```mermaid
flowchart TD
    subgraph Ursachen["<b>Ursachen für Data Leakage"]
        A[Skalierung vor<br/>Train-Test-Split]
        B[Feature Engineering<br/>auf Gesamtdaten]
        C[Imputation mit<br/>Gesamtstatistiken]
        D[Target-Information<br/>in Features]
    end
    
    A --> L[Data Leakage]
    B --> L
    C --> L
    D --> L
    
    L --> R[Überschätzte<br/>Modellperformance]
    R --> F[Schlechte Performance<br/>auf neuen Daten]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class R metric;
    class L,F stop;
```

### Mögliche Auswirkungen von Data Leakage

Durch Data Leakage kann die gemessene Leistung deutlich besser ausfallen als die Leistung bei neuen Daten. Beispiele aus verschiedenen Fachbereichen:

- **Sprachmodelle (LLMs):** Bei Aufgaben zum Textverständnis (CBT) verfälscht Leakage die Ergebnisse stark. Während die reale Leistung bei **19,41 %** liegt, täuscht der Kontakt mit Testdaten im Training einen Wert von **52,06 %** vor. Auch bei der SQuAD-Beantwortung steigt die Genauigkeit künstlich von ca. 42 % auf über 53 %.
    
- **Medizinische Diagnostik:** Bei der KI-basierten Altersschätzung aus MRT-Daten sinkt der Vorhersagefehler durch unzulässige Datenmischung fälschlicherweise von **6,2 auf 3,8 Jahre**. Ähnliche Verzerrungen zeigen sich bei der Vorhersage von Sepsis oder Demenz, wo die Trefferquoten (AUC) signifikant steigen.
    
- **Zufallsdaten & Statistik:** Selbst bei reinen Zufallszahlen entsteht ein scheinbarer Effekt. Erwartbar wäre eine Genauigkeit von 0,5 (Raten). Durch falsche Merkmalsauswahl auf dem gesamten Datensatz erreicht das Modell jedoch scheinbar **0,76**, ohne echten Vorhersagewert zu besitzen.
    
- **Politikwissenschaft:** Bei der Vorhersage von Bürgerkriegen schrumpfte der vermeintliche Vorsprung komplexer Modelle gegenüber simplen Methoden nach der Leakage-Korrektur von **0,14 auf 0,01** AUC-Punkte.
    

### Vermeidung von Data Leakage

**1. Erst splitten, dann transformieren**

```python
# FALSCH - Data Leakage!
data_scaled = scaler.fit_transform(data)  # Gesamtdaten
data_train, data_test = train_test_split(data_scaled)

# RICHTIG
data_train, data_test = train_test_split(data)
scaler.fit(data_train)
data_train_scaled = scaler.transform(data_train)
data_test_scaled = scaler.transform(data_test)
```

**2. Pipelines verwenden (siehe unten)**

Pipelines stellen automatisch sicher, dass `fit` nur auf Trainingsdaten angewendet wird:

```python
pipeline.fit(data_train, target_train)  # fit nur auf Training
pipeline.predict(data_test)             # nur transform auf Test
```

**3. Cross-Validation korrekt anwenden**

```python
from sklearn.model_selection import cross_val_score

# Pipeline innerhalb der Cross-Validation
scores = cross_val_score(pipeline, data_train, target_train, cv=5)
# Jeder Fold: fit auf Training, transform auf Validation
```

> **Wichtig**
>
> Neben der Trennung von Trainings- und Testdaten sollte auch die **Codierung und Skalierung getrennt** erfolgen. Statistiken (Mittelwert, Standardabweichung, Kategorien) dürfen nur aus den Trainingsdaten berechnet werden!

---
## Pipelines

Eine Pipeline verkettet mehrere Verarbeitungsschritte nacheinander. Die Ausgabe eines Schritts dient als Eingabe für den nächsten, bis am Ende das Ergebnis (z.B. eine Vorhersage) entsteht.

> [!TIP] Standardisieren<br>
> Pipelines als Default-Struktur nutzen, um Preprocessing, Modelltraining und Inferenz sauber zu kapseln.

### Vorteile von Pipelines

- **Beschleunigung der Datenaufbereitung** durch automatisierte Verkettung von Schritten
- **Konsistenz** bei der Anwendung auf Test- und neue Daten
- **Vermeidung von Data Leakage** durch korrekte Trennung von fit und transform
- **Einfache Reproduzierbarkeit** des gesamten Workflows
- **Vereinfachte Hyperparameter-Optimierung** mit GridSearchCV/RandomizedSearchCV

### Pipeline-Architektur

```mermaid
flowchart LR
    subgraph Input
        D[Rohdaten]
    end
    
    subgraph ColumnTransformer
        direction TB
        subgraph cat[Kategorisch]
            I1[Imputer] --> E[Encoder]
        end
        subgraph num[Numerisch]
            I2[Imputer] --> S[Scaler]
        end
    end
    
    subgraph Pipeline
        FS[Feature Selection] --> M[Predictor/Modell]
    end
    
    D --> cat
    D --> num
    cat --> FS
    num --> FS
    M --> P[Vorhersage]

    style cat fill:#f8fafc,stroke:#16a34a,stroke-width:2px
    style num fill:#f8fafc,stroke:#0284c7,stroke-width:2px

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class I1,I2,FS input;
    class E,S,P output;
```

### Beispiel: Einfache Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# Pipeline definieren
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression())
])

# Training - fit wird auf alle Schritte angewendet
pipeline.fit(data_train, target_train)

# Vorhersage - transform wird automatisch verkettet
target_pred = pipeline.predict(data_test)
```

---

## Pipeline und ColumnTransformer

In der Praxis werden oft beide Komponenten kombiniert: Ein ColumnTransformer innerhalb einer Pipeline verarbeitet unterschiedliche Spaltentypen in einem gemeinsamen Workflow.

### Funktionsvergleich

| Komponente            | Funktionsweise                                                                                                      | Einsatzbereich                                                                            |
| --------------------- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| **Pipeline**          | Verkettung von Transformatoren in **sequentieller** Reihenfolge, gefolgt von einem finalen Schätzer                 | Erstellen einer ML-Pipeline, die Daten erst transformiert und dann prognostiziert         |
| **ColumnTransformer** | Anwendung verschiedener Transformatoren auf verschiedene Spalten **parallel**, anschließend Verkettung der Ausgaben | Unterschiedliche Transformationen für verschiedene Datentypen (numerisch vs. kategorisch) |

### Kombinierte Anwendung

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Spalten definieren
numeric_features = ['age', 'income', 'hours_per_week']
categorical_features = ['education', 'occupation', 'marital_status']

# Transformationen für numerische Spalten
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Transformationen für kategorische Spalten
categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# ColumnTransformer kombiniert beide
preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# Vollständige Pipeline mit Preprocessor und Modell
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100))
])

# Training und Vorhersage
full_pipeline.fit(data_train, target_train)
target_pred = full_pipeline.predict(data_test)
```

---

## Eigenschaften von Pipelines

### Zugriff auf Zwischenergebnisse

Beim normalen `.fit()`- oder `.predict()`-Aufruf gibt eine scikit-learn Pipeline die Zwischenergebnisse der Transformationen **nicht direkt** zurück, da sie den sequenziellen Ablauf auf die Endvorhersage hin kapselt.

Werden transformierte Zwischenstände benötigt, lassen sie sich per Pipeline-Slicing (z. B. `full_pipeline[:-1].transform(...)`, siehe unten) abrufen oder für einzelne Teilschritte gezielt über `named_steps` anwenden.

### Zugriff auf Pipeline-Schritte

Einzelne Teilschritte und deren Eigenschaften sind jedoch zugänglich. Jeder Schritt wird als Tupel aus einem Namen und einem Transformer oder Modell definiert:

```python
# Zugriff auf einen bestimmten Schritt
scaler = pipeline.named_steps['scaler']

# Eigenschaften des Schritts abrufen
print(scaler.mean_)   # Mittelwerte (nach fit)
print(scaler.scale_)  # Skalierungsfaktoren

# Bei ColumnTransformer: Zugriff auf Unter-Transformer
preprocessor = full_pipeline.named_steps['preprocessor']
num_pipeline = preprocessor.named_transformers_['num']
```

### Wichtige Methoden

```python
# Nur transformieren (ohne Modell)
data_transformed = full_pipeline[:-1].transform(data_test)

# Feature-Namen nach Transformation abrufen (sklearn >= 1.0)
feature_names = full_pipeline[:-1].get_feature_names_out()

# Modellparameter abrufen
model = full_pipeline.named_steps['classifier']
print(model.feature_importances_)
```

---

## Pipelines in Keras

In Keras lassen sich **keine Pipelines** im Sinne von scikit-learn definieren. Es können jedoch verschiedene Vorverarbeitungsschritte direkt in das Modell integriert werden:

### Integrierbare Vorverarbeitungsschichten

| Schicht                        | Funktion                                                |
| ------------------------------ | ------------------------------------------------------- |
| **Normalization**              | Anpassung der Skalierung der Eingabedaten               |
| **CategoryEncoding**           | Umwandlung von kategorialen Daten in numerische Formate |
| **TextVectorization**          | Umwandlung von Textdaten in eine geeignete Form         |
| **Rescaling**                  | Reskalieren von Bilddaten                               |
| **RandomFlip, RandomRotation** | Daten-Augmentierung für Bilder                          |

### Beispiel: Preprocessing-Layer in Keras

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Normalization-Layer
normalizer = layers.Normalization()
normalizer.adapt(data_train)  # Statistiken lernen

# Modell mit integrierter Vorverarbeitung
model = keras.Sequential([
    normalizer,  # Preprocessing als Teil des Modells
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy')
model.fit(data_train, target_train, epochs=10)
```

### Vorteile der Integration

- Vereinfachter Workflow durch Kombination von Preprocessing und Modell
- Verbesserte Portabilität – das gespeicherte Modell enthält die Vorverarbeitung
- Konsistente Transformation bei Inferenz

---

## Weiterführende Ressourcen

- [scikit-learn Pipeline Documentation](https://scikit-learn.org/stable/modules/compose.html)
- [ColumnTransformer Guide](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
- [Data Leakage Explained](https://machinelearningmastery.com/data-leakage-machine-learning/)

## Abgrenzung zu verwandten Dokumenten

| Dokument | Frage |
|---|---|
| [Train-Test-Split](../prepare/train_test_split.html) | Wann müssen die Daten getrennt werden, damit die Pipeline keine Testdaten zum Lernen verwendet? |
| [Cross-Validation](../evaluate/cross_validation.html) | Wie wird die Vorverarbeitung für jeden Trainingsfold neu angepasst? |

---

**Version:** 1.1<br>
**Stand:** April 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
