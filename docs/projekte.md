---
layout: default
title: Praxisprojekte
nav_order: 5
description: Praktische ML-Projekte und Anwendungen
has_toc: true
---

# Praxisprojekte

Welche Art von Antwort soll das Modell liefern? Bei **Titanic** sagt es eine von zwei Klassen vorher. Bei **MPG** schätzt es einen Zahlenwert. Für beide Projekte genügt eines der unten verlinkten Notebooks. Die Übungen öffnen sich in Google Colab.

## Titanic – eine Klasse vorhersagen

**Projektfrage.** Wie gut kann ein Entscheidungsbaum anhand der verfügbaren Passagierdaten vorhersagen, ob eine Person überlebt hat? Die Zielspalte heißt `survived`.

1. **Daten vorbereiten.** Trennen Sie die Zielspalte von den Eingaben. Prüfen Sie, welche Angaben schon vor dem Ausgang der Reise bekannt waren. Lesen Sie zum [Train-Test-Split](concepts/prepare/train_test_split.html), warum die Testdaten bis zur Auswertung getrennt bleiben.
2. **Modell verstehen.** Lesen Sie die Einführung zum [Entscheidungsbaum](concepts/modeling/decision_tree.html). Öffnen Sie die [Titanic-Demo]({{ '/visualisierungen/entscheidungsbaum/' | relative_url }}) und verfolgen Sie einen Pfad von der ersten Frage bis zum Blatt. Welche Gruppe erreicht dieses Blatt?
3. **Modell trainieren.** Öffnen Sie das [Titanic-Notebook](https://colab.research.google.com/github/ralf-42/ML_Intro/blob/main/01_notebook/01_supervised/b110_sl_dt_titanic.ipynb) und führen Sie die Zellen der Reihe nach aus. Notieren Sie die Genauigkeit auf Trainings- und Testdaten.
4. **Fehler untersuchen.** Lesen Sie die [Konfusionsmatrix](concepts/evaluate/bewertung_klassifizierung.html) für die Testdaten. Wie viele tatsächlich Überlebende hat das Modell als verstorben eingestuft? Wie oft kam der umgekehrte Fehler vor?

**Ergebnis für die Projektbesprechung.** Zeigen Sie die Konfusionsmatrix mit beschrifteten Achsen. Erklären Sie einen Entscheidungsweg und beurteilen Sie anhand der beiden Genauigkeitswerte, wie gut sich das Modell auf neue Fälle überträgt. Übernehmen Sie dafür die Werte aus Ihrem Notebook. Die Demo kann eine andere Datenaufteilung verwenden.

## MPG – einen Zahlenwert schätzen

**Projektfrage.** Wie genau lässt sich aus Fahrzeugmerkmalen wie Gewicht und Motorleistung schätzen, wie viele Meilen ein Auto mit einer Gallone Kraftstoff fährt? Die Zielspalte `mpg` steht für *miles per gallon*.

1. **Daten vorbereiten.** Prüfen Sie, wie die Motorleistung `horsepower` erfasst wurde. Warum lässt sich ein Fragezeichen nicht direkt als Zahl verarbeiten? Vergleichen Sie die Lösung im Notebook mit den Möglichkeiten für [fehlende Werte](concepts/prepare/missing_values.html).
2. **Modell verstehen.** Lesen Sie die Einführung zur [linearen Regression](concepts/modeling/regression.html). Verändern Sie in der [Geraden-Demo]({{ '/visualisierungen/lineare_regression/' | relative_url }}) die Steigung. Vergleichen Sie die Abstände der Punkte zur Geraden mit der optimalen Lösung. Die Demo zeigt ein Merkmal, das Notebook verwendet mehrere.
3. **Modell trainieren.** Führen Sie das [MPG-Notebook](https://colab.research.google.com/github/ralf-42/ML_Intro/blob/main/01_notebook/01_supervised/B120_sl_lr_mpg.ipynb) aus. Notieren Sie das Bestimmtheitsmaß R² für Training und Test sowie den mittleren absoluten Fehler (MAE) auf den Testdaten.
4. **Fehler einordnen.** Lesen Sie, wie sich [MAE und R² unterscheiden](concepts/evaluate/bewertung_regression.html). Angenommen, für eine erste Schätzung wären im Mittel höchstens drei Meilen pro Gallone Abweichung akzeptabel. Erfüllt das Modell dieses Beispielziel?

**Ergebnis für die Projektbesprechung.** Fassen Sie die drei Kennzahlen in einer Tabelle zusammen. Formulieren Sie einen Satz zur durchschnittlichen Abweichung in Meilen pro Gallone und erklären Sie, warum einzelne Vorhersagen stärker abweichen können.

## Optionaler Ausbau

- **Titanic** – Untersuchen Sie mit [erklärbarer KI](concepts/xai_erklaerbare_ki.html), welche Merkmale bei einer einzelnen Vorhersage ins Gewicht fallen.
- **MPG** – Skizzieren Sie mit der [Gradio-Anleitung](deployment/Gradio_Deployment.html) eine Oberfläche mit Eingabefeldern und Einheiten. Prüfen Sie an einem bekannten Testfall, ob Anwendung und Notebook denselben Wert liefern.

## Eigene Projektidee

Auch für ein Clustering oder eine eigene Anwendung gilt dieselbe Reihenfolge. Beschreiben Sie die Frage, dokumentieren Sie die Datenbasis, begründen Sie die [Modellauswahl](concepts/modeling/modellauswahl.html) und legen Sie vor dem Training fest, wie Sie das [Ergebnis bewerten](concepts/04_evaluate.html). Für eine Segmentierung ohne vorgegebene Klassen hilft die [Bewertung von Clustern](concepts/evaluate/bewertung_clustering.html).

---

**Version:** 1.1<br>
**Stand:** Dezember 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
