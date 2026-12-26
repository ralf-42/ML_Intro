---
layout: default
title: Modelle bewerten
parent: Konzepte
nav_order: 4
has_children: true
description: Bewertung und Evaluation von ML-Modellen
---

# Modelle bewerten

In der Phase **Evaluate** geht es darum, wie gut ein Modell bei neuen Daten abschneidet. Die Wahl der Metrik richtet sich nach der Aufgabe. Die Validierungsdaten helfen bei der Modellauswahl. Die Testdaten bleiben der abschließenden Bewertung vorbehalten.

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

## Metriken nach Aufgabentyp

**[Allgemein](evaluate/bewertung_allgemein.html)** – *Was ist die Grundlogik der Modellbewertung?* Grundlagen der Modellbewertung: Trainings- vs. Testfehler, Bias-Variance-Tradeoff.

**[Klassifizierung](evaluate/bewertung_klassifizierung.html)** – *Welche Metriken zeigen, wie gut ein Klassifikationsmodell abschneidet?* Confusion Matrix, Precision, Recall, F1-Score und ROC-AUC.

**[Regression bewerten](evaluate/bewertung_regression.html)** – *Woran wird die Qualität eines Regressionsmodells gemessen?* R², MSE, RMSE, MAE und Residuenanalyse.

**[Clustering](evaluate/bewertung_clustering.html)** – *Wie wird bewertet, ob eine Clusterstruktur sinnvoll ist?* Silhouette-Koeffizient und weitere Cluster-Validierungsmetriken.

**[Anomalie](evaluate/bewertung_anomalie.html)** – *Wie werden Auffälligkeiten und Anomaly Scores interpretiert?* `decision_function`, Thresholds, Top-k-Review und Metriken für seltene Anomalien.

## Validierung und Unsicherheit

Bei der Kreuzvalidierung wechseln die Rollen der Datenblöcke zwischen Training und Validierung. Beim Bootstrapping entstehen durch Ziehen mit Zurücklegen neue Stichproben, mit denen sich die Streuung einer Kennzahl untersuchen lässt.

**[Cross-Validation](evaluate/cross_validation.html)** – *Wie liefert Kreuzvalidierung eine robuste Schätzung der Modellgüte?* K-Fold, Stratified K-Fold, Leave-One-Out und Time Series Split.

**[Bootstrapping](evaluate/bootstrapping.html)** – *Wie quantifiziert Resampling die Unsicherheit einer Schätzung?* Resampling-Verfahren zur Berechnung von Konfidenzintervallen und Modellunsicherheit.

## Overfitting vermeiden

**[Overfitting](evaluate/overfitting.html)** – *Woran wird Overfitting erkannt und wie wird es verhindert?* Learning Curves, Bias-Variance Tradeoff und praktische Gegenmaßnahmen.

**[Regularisierung](evaluate/regularisierung.html)** – Wie begrenzen L1, L2 und Elastic Net die Anpassung an zufällige Schwankungen?

## Hyperparameter optimieren

**[Hyperparameter-Tuning](evaluate/hyperparameter_tuning.html)** – Welche Einstellungen finden Grid Search, Random Search und bayessche Optimierung? Wie gut schneiden sie bei derselben Validierung ab?
