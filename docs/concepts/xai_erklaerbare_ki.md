---
layout: default
title: Erklärbare KI (XAI)
parent: Vorhersagen erklären (XAI)
grand_parent: Konzepte
nav_order: 1
description: "Explainable AI: lokale und globale Erklärungen, SHAP, LIME, ALE, Counterfactuals, Fairness, Stabilität und Grenzen"
has_toc: true
---

# Erklärbare KI (XAI)
{: .no_toc }

Explainable AI macht Modellvorhersagen prüfbar. Es zeigt, welche Merkmale ein Modell nutzt, wie einzelne Vorhersagen zustande kommen und wo Erklärungen selbst unsicher oder missverständlich werden.

---

**Ausprobieren**

- [Titanic mit SHAP und LIME]({{ '/visualisierungen/xai_shap_lime/' | relative_url }}) – Welche Merkmale sprechen bei einer bestimmten Person für das Überleben? Wie unterscheidet sich diese lokale Erklärung von der globalen Permutationswichtigkeit?

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Einordnung

Bei einem Entscheidungsbaum lässt sich der Weg zur Vorhersage von der Wurzel bis zum Blatt verfolgen. Bei einem Random Forest, einem neuronalen Netz oder einem komplexen Ensemble ist dieser Weg schwerer nachzuvollziehen. XAI-Verfahren untersuchen nach dem Training, wie das Modell von den Eingaben zur Vorhersage kommt.

```mermaid
flowchart LR
    A["Eingabedaten"] --> B["ML-Modell"]
    B --> C["Vorhersage"]
    B -.-> D["XAI-Erklärung"]
    D --> E["Prüfen<br>Begründen<br>Kommunizieren"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class A input;
    class C,E output;
```

XAI ersetzt keine Modellbewertung. Eine plausible Erklärung kann zu einem schlechten Modell gehören, und eine unplausible Erklärung kann ein Datenproblem sichtbar machen. Im ML-Workflow liegt XAI deshalb nach Training und Evaluation: Erst wird geprüft, ob das Modell tragfähig ist; danach wird untersucht, worauf es seine Vorhersagen stützt.

> [!WARNING] Typischer Fehler<br>
> Eine XAI-Erklärung beschreibt die Logik des trainierten Modells, nicht automatisch die reale Ursache in der Welt. Wenn SHAP zeigt, dass `sex` im Titanic-Modell stark wirkt, ist damit eine Modellabhängigkeit erklärt, aber keine kausale Aussage bewiesen.

---

## Grundbegriffe

Eine **lokale** Erklärung bezieht sich auf eine einzelne Vorhersage. Warum prognostiziert das Modell etwa für eine bestimmte Person eine hohe Überlebenschance? Eine **globale** Erklärung zeigt, welche Merkmale über viele Fälle hinweg wichtig sind. **Modell-agnostische** Verfahren arbeiten allein mit den Ein- und Ausgaben des Modells. **Modellspezifische** Verfahren nutzen auch seine interne Struktur.

| Begriff | Bedeutung im XAI-Kontext |
|---|---|
| **Black Box** | Modell mit schwer einsehbarer Entscheidungslogik, z. B. Random Forest, Gradient Boosting oder neuronales Netz |
| **Feature Attribution** | Zuordnung eines Vorhersagebeitrags zu einzelnen Merkmalen |
| **Perturbation** | Systematisches Verändern von Eingaben, um den Einfluss auf die Vorhersage zu messen |
| **Surrogate-Modell** | Einfaches Ersatzmodell, das das Verhalten eines komplexeren Modells approximiert |
| **Counterfactual** | Alternative Eingabe, bei der das Modell eine andere Entscheidung treffen würde |

Wie reagiert das Modell, wenn sich die Eingaben gezielt ändern? Solche Änderungen heißen Perturbationen. LIME erzeugt ähnliche Datenpunkte in der Umgebung eines Einzelfalls. Permutation Importance vertauscht die Werte eines Merkmals im Testdatensatz und misst den Leistungsabfall. SHAP-Varianten untersuchen den Beitrag eines Merkmals in verschiedenen Merkmalskombinationen.

---

## Methodische Landkarte

Die Kursstruktur trennt XAI bewusst in zwei Stufen. Zuerst werden die Kernmethoden für den Einstieg behandelt: globale Verfahren, danach lokale Erklärungen. Darauf aufbauend folgen fortgeschrittene Fragen wie Fairness, Stabilität, interpretierbare Ersatzmodelle, Interaktionen und kausale Grenzen.

```mermaid
flowchart TD
    XAI["XAI im Kurs"] --> G["Global:<br>Gesamtmodell verstehen"]
    XAI --> L["Lokal:<br>Einzelvorhersage erklären"]
    XAI --> F["Fortgeschritten:<br>Erklärungen prüfen"]

    G --> G1["Feature Importance"]
    G --> G2["Permutation Importance"]
    G --> G3["SHAP Global"]
    G --> G4["ALE"]
    G --> G5["Sobol"]

    L --> L1["LIME"]
    L --> L2["ELI5 Prediction"]
    L --> L3["SHAP Waterfall"]
    L --> L4["Ceteris Paribus"]
    L --> L5["Counterfactuals"]

    F --> F1["Fairness & Bias"]
    F --> F2["Stabilität"]
    F --> F3["Surrogate & EBM"]
    F --> F4["Interaktionen"]
    F --> F5["Kausalitätsgrenzen"]
    F --> F6["Anchors"]
    F --> F7["Example-Based"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class XAI input;
    class G1,G2,G3,G4,G5,L1,L2,L3,L4,L5,F1,F2,F3,F4,F5,F6,F7 output;
```

Diese Reihenfolge ist didaktisch sinnvoll: Zuerst entsteht ein Überblick über das Modellverhalten. Danach werden einzelne Fälle untersucht. Erst dann lohnt sich die kritischere Frage, ob die Erklärung stabil, fair, kausal interpretierbar oder nur eine fragile Approximation ist.

---

## Globale Erklärungen

Globale Erklärungen beantworten die Frage, welche Merkmale das Modell insgesamt nutzt. Sie eignen sich für den ersten Modellcheck, für Fachgespräche und für die Suche nach Datenproblemen. Sie sind aber keine Einzelfallbegründung: Ein global wichtiges Feature muss für eine konkrete Person nicht den Ausschlag geben.

### Feature Importance

Feature Importance ist bei baumbasierten Modellen direkt verfügbar. Beim Random Forest misst sie, wie stark ein Merkmal über alle Bäume hinweg zur Aufteilung der Daten beiträgt. Im Titanic-Beispiel liefert das schnell eine Rangfolge, in der `sex` und `pclass` dominieren.

Die Wichtigkeitswerte lassen sich ohne zusätzliche Bibliothek ablesen. Sie zeigen, wie wichtig ein Merkmal ist, aber nicht, in welche Richtung es wirkt. Die Interpretation wird schwieriger, wenn mehrere Merkmale miteinander korrelieren und ähnliche Informationen enthalten.

```python
feature_importance = DataFrame({
    "Feature": data_train.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)
```

### Permutation Importance mit ELI5

Permutation Importance misst, wie stark die Modellleistung sinkt, wenn die Werte eines Features im Testdatensatz zufällig gemischt werden. Wenn das Modell danach deutlich schlechter wird, war das Feature wichtig. ELI5 macht diese Logik mit wenig Code sichtbar und eignet sich deshalb gut für den Einstieg.

Die Permutationswichtigkeit lässt sich unabhängig vom Modelltyp berechnen. Als globales Maß erklärt sie keine einzelne Vorhersage. Bei stark korrelierten Merkmalen kann sie den Einfluss eines Merkmals unterschätzen, weil ein anderes ähnliche Informationen liefert.

```python
perm = PermutationImportance(model, random_state=42).fit(data_test, target_test)
df_weights = eli5.explain_weights_df(perm, feature_names=data_train.columns.tolist())
```

### SHAP Global

SHAP ordnet Features Beiträge zu, die auf Shapley-Werten aus der Spieltheorie beruhen. Global entsteht daraus ein aggregierter Blick: Welche Features liefern im Durchschnitt große Beiträge zur Vorhersage? Anders als einfache Feature Importance kann SHAP zusätzlich zeigen, ob hohe oder niedrige Feature-Werte die Vorhersage eher erhöhen oder senken.

SHAP stellt die berechneten Beiträge der Merkmale grafisch dar. Für die Interpretation ist die Baseline wichtig. Dieser Ausgangswert des Modells kann vom tatsächlichen Anteil der Klasse im Datensatz abweichen.

```python
shap_explainer = shap.TreeExplainer(model)
shap_values_global = shap_explainer(data_train)
shap.plots.bar(shap_values_global[:, :, 1])
```

### ALE - Accumulated Local Effects

ALE zeigt, wie sich die Modellvorhersage verändert, wenn ein einzelnes Feature in lokalen Intervallen steigt oder fällt. Es ist eng verwandt mit Partial Dependence, vermeidet aber einen wichtigen Fehler: Es wertet nicht systematisch unrealistische Feature-Kombinationen aus, die bei korrelierten Merkmalen entstehen können.

Im Titanic-Beispiel eignet sich ALE für Fragen wie: Wie verändert sich die Überlebenschance mit dem Alter? Wie wirken die diskreten Merkmale `sex` und `pclass`? Für Einsteiger reicht ein kurzer Hinweis, dass PDP und ICE verwandte Verfahren sind. Im Kurs wird ALE bevorzugt, weil es bei korrelierten Features robuster ist.

```python
result = ale(
    X=data_train,
    model=model,
    feature=["age"],
    feature_type="continuous",
    grid_size=20,
)
```

### Sobol-Indizes

Sobol-Indizes stammen aus der globalen Sensitivitätsanalyse. Sie zerlegen die Varianz der Modellvorhersagen in Anteile, die einzelnen Features und deren Interaktionen zugeschrieben werden. Im Kurs ist Sobol als Vertiefung einzuordnen, nicht als Einstiegsmethode.

Sobol-Indizes zeigen, wie stark einzelne Merkmale und ihre Wechselwirkungen zur Varianz beitragen. Die Berechnung erfordert viele Modellaufrufe und klar definierte Wertebereiche. Bei kategorischen Merkmalen wie `sex` oder `pclass` müssen die erzeugten Werte realistischen Kategorien entsprechen.

---

## Lokale Erklärungen

Lokale Erklärungen beantworten, warum eine konkrete Vorhersage entstanden ist. Im Titanic-Beispiel werden dafür Rose und Jack als bewusst einfache Testpersonen verwendet. Das erleichtert den Abgleich mit Domänenwissen: Geschlecht und Passagierklasse sollten im Modell eine sichtbare Rolle spielen.

### LIME

LIME trainiert ein einfaches lokales Ersatzmodell um den zu erklärenden Datenpunkt. Dazu werden ähnliche Datenpunkte erzeugt, vom Black-Box-Modell bewertet und nach Nähe zum Original gewichtet. Die Koeffizienten des lokalen Ersatzmodells liefern dann die Erklärung.

LIME ist für Einsteiger gut zugänglich, weil die Idee anschaulich ist: In der unmittelbaren Umgebung eines Falls wird ein einfaches Modell gebaut. Die Grenze liegt in der Stabilität. Kleine Änderungen am Sampling oder am Seed können die lokale Erklärung verändern, besonders wenn Features korreliert oder Datenpunkte am Rand der Datenverteilung liegen.

```python
lime_explainer = LimeTabularExplainer(
    data_train.values,
    feature_names=data_train.columns.tolist(),
    class_names=["Not Survived", "Survived"],
    mode="classification",
)

rose_lime_exp = lime_explainer.explain_instance(
    rose.iloc[0].values,
    model.predict_proba,
    num_features=5,
)
```

### ELI5 Prediction

ELI5 zeigt neben der Permutation Importance auch die Beiträge einzelner Merkmale zu einer Vorhersage in einer Tabelle. Die Darstellung bietet weniger Möglichkeiten als SHAP, lässt sich aber ohne Vorkenntnisse zu Shapley-Werten lesen.

**Grenze:** Je nach Modell arbeitet ELI5 auf internen Skalen wie Log-Odds. Das muss erklärt werden, sonst werden Gewichte schnell mit Prozentpunkten verwechselt.

### SHAP lokal

Lokale SHAP-Erklärungen zeigen, wie sich die Vorhersage von einer Baseline zur konkreten Modellvorhersage aufbaut. Waterfall Plots sind dafür besonders geeignet: Positive Beiträge schieben die Vorhersage nach oben, negative nach unten.

Im Titanic-Beispiel wird sichtbar, dass Rose vor allem durch `sex=weiblich` und `pclass=1` eine höhere Überlebenschance erhält, während Jack durch `sex=männlich` und `pclass=3` nach unten gedrückt wird. Diese Lesart ist verständlich, solange klar bleibt: SHAP erklärt die Modellrechnung, nicht die historische Realität.

```python
rose_shap = shap_explainer(rose)
shap.plots.waterfall(rose_shap[0, :, 1])
```

### InterpretML

InterpretML bündelt mehrere XAI-Verfahren unter einer einheitlichen API und bietet interaktive Darstellungen. Im Kurs wird es vor allem genutzt, um lokale SHAP-basierte Erklärungen für Rose und Jack vergleichbar darzustellen.

Für den Einstieg ist InterpretML nicht zwingend nötig. Der Mehrwert entsteht, wenn Erklärungen explorativ untersucht oder in einem Dashboard präsentiert werden sollen. Für einfache Demonstrationen ist der Setup-Aufwand höher als bei LIME oder direktem SHAP.

### Ceteris Paribus

Ceteris-Paribus-Analysen variieren ein Feature, während alle anderen gleich bleiben. Damit beantworten sie eine leicht verständliche Frage: Was passiert mit der Vorhersage, wenn Jack in einer anderen Klasse gereist wäre? Oder wenn Rose ein anderes Alter hätte?

Die Methode beantwortet eine Was-wäre-wenn-Frage zum Modell. Eine andere Passagierklasse kann die vorhergesagte Überlebenschance verändern. Daraus folgt keine Aussage darüber, ob die Person damals in einer anderen Klasse tatsächlich überlebt hätte.

### Counterfactual Explanations

Counterfactuals suchen minimale Änderungen, die die Modellentscheidung kippen. Im Titanic-Beispiel wird für Jack gesucht, welche Kombinationen die prognostizierte Überlebenschance über 50 Prozent heben würden. Das macht die Modellgrenze verständlich: Welche Eigenschaften müssten anders sein, damit das Modell anders entscheidet?

Fortgeschritten wird diese Methode erst, wenn realistische Nebenbedingungen einbezogen werden. Nicht jedes Feature ist veränderbar, und nicht jede rechnerisch minimale Änderung ist fachlich sinnvoll. Gerade sensitive Merkmale wie Geschlecht dürfen nicht als Handlungsempfehlung missverstanden werden.

> [!IMPORTANT] Counterfactuals richtig lesen<br>
> Ein Counterfactual zeigt, welche Eingabe das Modell anders bewerten würde. Es ist keine Empfehlung, eine reale Eigenschaft zu ändern, und kein Beweis für eine kausale Wirkung.

---

## Fortgeschrittene XAI-Themen

Wie belastbar ist eine Erklärung? Gilt sie für unterschiedliche Personengruppen gleichermaßen? Und welche Schlussfolgerungen lassen die Ergebnisse überhaupt zu?

### Fairness und Bias

Fairness-Analysen prüfen, ob Modellleistung und Modellentscheidungen zwischen Gruppen unterschiedlich ausfallen. Beim Titanic-Datensatz sind `sex` und `pclass` naheliegende Analyseachsen, weil sie im Modell stark wirken. Ein Vergleich von Selection Rate, Accuracy oder Fehlerraten zeigt, ob das Modell Gruppen systematisch verschieden behandelt.

XAI macht solche Muster sichtbar, bewertet sie aber nicht automatisch moralisch oder rechtlich. In historischen Daten können reale Ungleichheiten enthalten sein; ein Modell kann diese reproduzieren. Für Unterricht und Projektarbeit ist genau diese Unterscheidung wichtig: Erklärbarkeit zeigt die Abhängigkeit, Fairness bewertet ihre Tragfähigkeit.

### Robustheit und Stabilität

Eine Erklärung ist nur dann brauchbar, wenn sie nicht bei jedem Seed oder Split stark kippt. Deshalb werden LIME-Gewichte über mehrere Läufe und SHAP-Ergebnisse über verschiedene Train-Test-Splits verglichen. Wenn `sex` und `pclass` stabil oben bleiben, ist diese Kernaussage robuster als die genaue Rangfolge schwacher Features wie `sibsp` oder `parch`.

Ein einzelner Lauf kann eine plausible Erklärung liefern. Erst der Vergleich mehrerer Läufe zeigt, welche Aussagen stabil bleiben und welche vom jeweiligen Lauf abhängen.

### Surrogate Models und EBM

Ein globales Surrogate-Modell approximiert die Vorhersagen einer Black Box mit einem einfacheren Modell, etwa einem flachen Decision Tree. So entsteht eine lesbare Annäherung an das Modellverhalten. Die Qualität dieses Surrogates muss aber gegen die Black-Box-Vorhersagen gemessen werden; sonst erklärt der Baum nur sich selbst.

Explainable Boosting Machines (EBM) gehen einen anderen Weg. Sie sind von Anfang an interpretierbare Modelle, die Feature-Effekte additiv lernen und trotzdem oft gute Leistung erreichen. Damit wird eine wichtige Projektfrage sichtbar: Nicht jedes Problem braucht eine Black Box plus XAI. Manchmal ist ein direkt interpretierbares Modell die bessere Entscheidung.

### SHAP Interaction Values

Feature-Interaktionen beschreiben, dass zwei Merkmale gemeinsam anders wirken als isoliert. Im Titanic-Beispiel ist `sex x pclass` fachlich plausibel: Geschlecht und Klasse prägen zusammen das Muster der Überlebenswahrscheinlichkeit. SHAP Interaction Values machen solche gemeinsamen Beiträge sichtbar.

Diese Analyse ist fortgeschritten, weil die Interpretation schnell komplex wird. Sie eignet sich, wenn einfache Feature-Ranglisten nicht mehr reichen oder wenn Fachwissen nahelegt, dass Merkmale zusammen wirken.

### Kausalität und Korrelation

XAI-Erklärungen sind keine Kausalmodelle. SHAP, LIME, ALE und Feature Importance zeigen, wie ein trainiertes Modell seine Inputs nutzt. Sie beantworten nicht, was in der realen Welt passiert wäre, wenn ein Merkmal geändert worden wäre.

Diese Grenze lässt sich mit einer Proxy-Frage demonstrieren: Was passiert, wenn ein sensibles Feature entfernt wird? Häufig bleiben Stellvertretermerkmale im Datensatz, die ähnliche Information tragen. Ein Modell ohne `sex` kann also weiterhin geschlechtsnahe Muster über andere Variablen nutzen. Genau deshalb reicht "Feature entfernen" als Fairness-Maßnahme selten aus.

### Anchors

Anchors sind lokale Wenn-dann-Regeln. Sie suchen Bedingungen, unter denen eine Vorhersage mit hoher Wahrscheinlichkeit stabil bleibt, etwa: Wenn `sex=weiblich` und `pclass=1`, dann prognostiziert das Modell mit hoher Präzision "überlebt". Anders als LIME oder SHAP liefern Anchors keine Gewichte, sondern Regeln.

Regeln sind für Fachbereiche oft leichter lesbar als Balkendiagramme. Ihre Grenze liegt in der Abdeckung: Eine präzise Regel kann nur für einen kleinen Teil des Datenraums gelten. Deshalb werden Precision und Coverage zusammen betrachtet.

### Beispielbasierte Erklärungen

Example-Based Explanations erklären nicht über Gewichte, sondern über ähnliche Fälle. Ein k-nearest-neighbors-Vergleich kann zeigen, welchen Trainingsfällen Rose oder Jack ähneln. Prototypen zeigen repräsentative Fälle einer Klasse, Gegenbeispiele zeigen ähnliche Fälle mit anderer Vorhersage.

Dieser Ansatz ist intuitiv, weil Menschen häufig über Vergleiche argumentieren: "Dieser Fall ähnelt jenen Fällen." Die Grenze ist die gewählte Distanzmetrik. Wenn Skalierung, Kodierung oder Feature-Auswahl schlecht gewählt sind, werden scheinbar ähnliche Fälle fachlich unpassend.

---

## Framework- und Methodenvergleich

Die folgende Tabelle ordnet die im Kurs eingesetzten Methoden nach Einsatzbereich. Die Spalte Einstieg beschreibt nicht die wissenschaftliche Qualität, sondern die Einstiegshürde im Unterricht.

| Methode | Scope | Typischer Nutzen | Grenze | Einstieg |
|---|---|---|---|---|
| Feature Importance | Global | Schnelle Rangfolge bei Tree-Modellen | Keine Richtung, Verzerrung bei Korrelation | sehr leicht |
| Permutation Importance | Global | Modellunabhängige Wichtigkeit über Leistungsverlust | Schwierig bei korrelierten Features | leicht |
| SHAP Global | Global | Aggregierte Attribution mit Richtung | Konzeptuell anspruchsvoller | mittel |
| ALE | Global | Feature-Effekte bei Korrelation robuster darstellen | Weniger bekannt, Interpretation erfordert Kontext | mittel |
| Sobol | Global | Varianz und Interaktionen untersuchen | Rechenintensiv, abstrakt | schwer |
| LIME | Lokal | Einzelne Vorhersage intuitiv erklären | Instabil bei Sampling und Randfällen | leicht |
| ELI5 Prediction | Lokal | Schnelle lokale Beitragsdarstellung | Interne Skalen können verwirren | leicht |
| SHAP Waterfall | Lokal | Merkmalsbeiträge zu einer Vorhersage | Baseline und Klassenbezug müssen klar sein | mittel |
| Ceteris Paribus | Lokal | Was-wäre-wenn-Fragen beantworten | Keine kausale Aussage | leicht |
| Counterfactuals | Lokal | Entscheidungsgrenze sichtbar machen | Änderbarkeit und Plausibilität nötig | leicht bis mittel |
| Fairness/Bias | Prüfung | Gruppenunterschiede sichtbar machen | Normative Bewertung bleibt extern | mittel |
| Stabilitätschecks | Prüfung | Belastbarkeit von Erklärungen prüfen | Mehr Rechenzeit und Wiederholungen | mittel |
| Surrogate/EBM | Modellstrategie | Interpretierbare Alternative oder Approximation | Fidelity muss gemessen werden | mittel |
| Anchors | Lokal | Lesbare Wenn-dann-Regeln | Präzision ohne Coverage reicht nicht | mittel |
| Example-Based | Lokal | Ähnliche Fälle, Prototypen, Gegenbeispiele | Abhängig von Distanzmetrik | mittel |

---

## Entscheidungshilfe

```mermaid
flowchart TD
    START["Was soll erklärt werden?"] --> Q1{"Gesamtmodell<br>oder Einzelfall?"}
    Q1 -->|"Gesamtmodell"| G1{"Schneller Überblick?"}
    Q1 -->|"Einzelfall"| L1{"Beitragsgewichte<br>oder Was-wäre-wenn?"}

    G1 -->|"Ja"| FI["Feature Importance<br>oder Permutation"]
    G1 -->|"Nein"| G2{"Feature-Effekt<br>oder Attribution?"}
    G2 -->|"Effekt"| ALE["ALE"]
    G2 -->|"Attribution"| SHAPG["SHAP Global"]

    L1 -->|"Gewichte"| L2{"Einstieg<br>oder fundiert?"}
    L2 -->|"Einstieg"| LIME["LIME / ELI5"]
    L2 -->|"Fundiert"| SHAPL["SHAP Waterfall"]
    L1 -->|"Was-wäre-wenn"| CP["Ceteris Paribus<br>oder Counterfactuals"]

    START --> Q2{"Erklärung prüfen?"}
    Q2 -->|"Gruppen"| FAIR["Fairness/Bias"]
    Q2 -->|"Schwankung"| STAB["Stabilität"]
    Q2 -->|"Alternatives Modell"| EBM["Surrogate / EBM"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef metric fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class START input;
    class Q1,G1,L1,G2,L2,Q2 metric;
    class FI,ALE,SHAPG,LIME,SHAPL,CP,FAIR,STAB,EBM output;
```

In Kursprojekten reicht für den Einstieg meist eine Kombination aus Feature Importance, Permutation Importance, LIME und SHAP Waterfall. Für belastbarere Aussagen kommen ALE, Counterfactuals und Stabilitätschecks hinzu. Sobald Modelle in sensiblen Kontexten eingesetzt werden, gehören Fairness-Analysen und Kausalitätsgrenzen zur Mindestdiskussion.

---

## Best Practices

Zuerst geht es um die wichtigsten Merkmale im gesamten Modell, dann um zwei bis drei Einzelfälle. Bleiben die Erklärungen bei wiederholten Läufen stabil? Passen sie zum Fachwissen? Bei der Titanic wäre ein großer Einfluss von `sex` und `pclass` historisch plausibel. Steht ein zufälliges oder technisch erzeugtes Merkmal an der Spitze, lohnt sich eine Prüfung auf Datenleckage.

Eine einzelne Methode reicht selten. Feature Importance liefert Tempo, SHAP liefert Richtung, LIME liefert einen intuitiven lokalen Einstieg, Ceteris Paribus macht Modellgrenzen als Was-wäre-wenn-Frage sichtbar. Widersprechen sich Methoden, ist das kein Fehler der Dokumentation, sondern ein Analysehinweis.

> [!TIP] Robuste XAI-Auswertung<br>
> Eine Erklärung wird belastbarer, wenn globale und lokale Verfahren dieselbe Kernaussage stützen und diese Aussage über mehrere Seeds oder Splits stabil bleibt.

---

## Grenzen von XAI

Am Titanic-Beispiel zeigt sich, wie schnell sensible Merkmale in eine Vorhersage einfließen. Dass ein Merkmal für das Modell wichtig ist, rechtfertigt seine Verwendung noch nicht. Auch eine plausible Erklärung beschreibt zunächst das Verhalten des Modells. Sie belegt keine Ursache, und ein einzelner Fall lässt sich nicht ohne Weiteres auf alle Fälle übertragen.

Nicht geeignet ist XAI als Ersatz für Datenprüfung, Modellvalidierung oder fachliche Verantwortung. Ein gut erklärtes Modell kann unfair sein. Ein faires Modell kann schwer erklärbar sein. Und ein erklärbares Modell kann trotzdem schlecht generalisieren.

---

## Weiterführende Ressourcen

| Thema | Ressource |
|---|---|
| LIME | [github.com/marcotcr/lime](https://github.com/marcotcr/lime) |
| SHAP | [shap.readthedocs.io](https://shap.readthedocs.io/) |
| ELI5 | [eli5.readthedocs.io](https://eli5.readthedocs.io/) |
| InterpretML und EBM | [interpret.ml](https://interpret.ml/) |
| ALE | [PyALE](https://github.com/DanaJomar/PyALE) |
| Sobol/SALib | [salib.readthedocs.io](https://salib.readthedocs.io/) |
| Anchors und Counterfactuals | [alibi-explain.readthedocs.io](https://alibi-explain.readthedocs.io/) |

Zentrale Paper: Ribeiro et al. (2016) zu LIME, Lundberg & Lee (2017) zu SHAP und Apley & Zhu (2020) zu ALE.

---

## Zusammenfassung

> [!SUCCESS] Kernpunkte<br>
> XAI erklärt Modellverhalten aus mehreren Perspektiven. Für den Einstieg reichen globale Wichtigkeiten, LIME und lokale SHAP-Erklärungen; für belastbare Projektarbeit kommen ALE, Counterfactuals, Fairness, Stabilität und Kausalitätsgrenzen hinzu. Entscheidend ist nicht die Anzahl der Plots, sondern ob die Erklärung fachlich plausibel, stabil und korrekt eingeordnet ist.

## Abgrenzung zu verwandten Dokumenten

| Thema | Abgrenzung |
|---|---|
| [Modellauswahl](./modeling/modellauswahl.html) | Modellauswahl entscheidet, ob ein interpretierbares Modell von Anfang an genügt; XAI erklärt zusätzlich oder nachträglich trainierte Modelle. |
| [Random Forest](./modeling/random-forest.html) | Random Forest behandelt Modelllogik und Feature Importance; XAI vergleicht diese Erklärung mit modell-agnostischen und lokalen Verfahren. |
| [Bewertung Klassifizierung](./evaluate/bewertung_klassifizierung.html) | Klassifikationsmetriken bewerten Vorhersagequalität; XAI untersucht, welche Merkmale die Vorhersagen treiben. |
| [Hyperparameter-Tuning](./evaluate/hyperparameter_tuning.html) | Tuning optimiert Modellparameter; XAI prüft, ob das optimierte Modell fachlich nachvollziehbar bleibt. |

---

**Version:** 1.4<br>
**Stand:** Dezember 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
