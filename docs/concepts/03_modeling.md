---
layout: default
title: Modelle auswählen
parent: Konzepte
nav_order: 3
has_children: true
description: Machine Learning Modelle und Algorithmen
---

# Modelle auswählen

Die Modellierung (**Modeling**) beginnt mit der Frage, was das Modell leisten soll. Für eine Vorhersage mit bekannten Zielwerten eignen sich überwachte Verfahren. Wer zunächst Gruppen oder auffällige Fälle sucht, kann ohne Zielwerte beginnen.

---

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

## Modellauswahl

Einstiegspunkt für die systematische Auswahl des passenden Algorithmus.

**[Modellauswahl](modeling/modellauswahl.html)** – *Welche Kriterien entscheiden über die Modellwahl?* Systematische Strategien zur Auswahl des optimalen Algorithmus für verschiedene Problemstellungen.

**[Modell-Steckbriefe](modeling/modell-steckbriefe.html)** – *Welches Modell eignet sich für welchen Anwendungsfall?* Kompakte Übersicht aller wichtigen ML-Algorithmen mit Vor- und Nachteilen.

## Überwachtes Lernen (Supervised Learning)

**[Entscheidungsbaum](modeling/decision_tree.html)** – Welche Folge von Fragen führt zu einer Klasse oder einem Zahlenwert?

**[Regressionsmodelle](modeling/regression.html)** – Die lineare Regression schätzt einen Zahlenwert wie die Kraftstoffeffizienz. Die logistische Regression schätzt eine Klassenwahrscheinlichkeit.

## Unüberwachtes Lernen (Unsupervised Learning)

**[K-Means & DBSCAN](modeling/kmeans-dbscan.html)** – Wie lassen sich ähnliche Beobachtungen gruppieren? Vergleichen Sie die Gruppierung nach Abständen mit der Gruppierung nach Dichte.

**[Isolation Forest](modeling/isolation-forest.html)** – Welche Beobachtungen lassen sich mit wenigen zufälligen Trennungen isolieren?

**[Apriori](modeling/apriori.html)** – Welche Produkte werden häufig zusammen gekauft? Aus Transaktionen entstehen Regeln für gemeinsam auftretende Merkmale.

## Dimensionsreduktion

**[PCA und LDA](modeling/pca-lda.html)** – Welche Information soll bei weniger Dimensionen erhalten bleiben? Die Hauptkomponentenanalyse (PCA) sucht ohne Klassenlabels die Richtungen mit der größten Varianz. Die lineare Diskriminanzanalyse (LDA) nutzt bekannte Klassenlabels, um die Klassen möglichst gut voneinander zu trennen.

## Deep Learning

Neuronale Netze für komplexe Muster in Bildern, Text und Sequenzen.

**[Neuronale Netze](modeling/neuronale-netze.html)** – *Wie lernen neuronale Netze aus Daten?* Grundlagen: Architektur, Aktivierungsfunktionen und Training.

**[Spezielle NN](modeling/spezielle-neuronale-netze.html)** – *Welche Netzarchitektur eignet sich für Bilder, Zeitreihen oder Anomalien?* CNN (Computer Vision), RNN/LSTM (Zeitreihen) und AutoEncoder.

## Ensemble-Methoden

**[Ensemble-Methoden](modeling/ensemble.html)** – Wann hilft die Kombination mehrerer Modelle? Der Überblick vergleicht Bagging, Boosting und Stacking.

**[Random Forest](modeling/random-forest.html)** – Wie entsteht aus vielen unterschiedlich trainierten Entscheidungsbäumen eine gemeinsame Vorhersage?

**[XGBoost](modeling/xgboost.html)** – Wie verbessert jeder zusätzliche Baum die bisherige Schätzung beim Gradient Boosting?

**[Stacking](modeling/stacking.html)** – Wie lernt ein weiteres Modell aus den Vorhersagen verschiedener Basismodelle?

## Automatisierung

**[AutoML](modeling/automl.html)** – *Wie automatisiert PyCaret den ML-Workflow?* Workflow-Automatisierung von Datenvorbereitung bis Modellauswahl.

## Weiterführend

[Prepare nach Modell](prepare/prepare_nach_modell.html) hilft bei Entscheidungen zu fehlenden Werten, Skalierung, Kodierung und Ausreißern.
