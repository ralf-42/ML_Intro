---
layout: default
title: Modelle bewerten
parent: Konzepte
nav_order: 4
has_children: true
description: Bewertung und Evaluation von ML-Modellen
---

# Modelle bewerten

In der Phase **Evaluate** prüfen Sie, wie gut ein Modell bei neuen Daten abschneidet. Wählen Sie zuerst eine Metrik für die Aufgabe. Nutzen Sie Validierungsdaten für Modellentscheidungen und halten Sie die Testdaten für die abschließende Bewertung zurück.

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

## Metriken nach Aufgabentyp

**[Allgemein](evaluate/bewertung_allgemein.html)** – *Wie wird die Grundlogik der Modellbewertung verstanden?* Grundlagen der Modellbewertung: Trainings- vs. Testfehler, Bias-Variance-Tradeoff.

**[Klassifizierung](evaluate/bewertung_klassifizierung.html)** – *Welche Metriken zeigen, ob ein Klassifikationsmodell wirklich taugt?* Confusion Matrix, Precision, Recall, F1-Score und ROC-AUC.

**[Regression bewerten](evaluate/bewertung_regression.html)** – *Woran wird die Qualität eines Regressionsmodells gemessen?* R², MSE, RMSE, MAE und Residuenanalyse.

**[Clustering](evaluate/bewertung_clustering.html)** – *Wie wird bewertet, ob eine Clusterstruktur sinnvoll ist?* Silhouette-Koeffizient und weitere Cluster-Validierungsmetriken.

**[Anomalie](evaluate/bewertung_anomalie.html)** – *Wie werden Auffälligkeiten und Anomaly Scores interpretiert?* `decision_function`, Thresholds, Top-k-Review und Metriken für seltene Anomalien.

## Validierung und Unsicherheit

Bei der Kreuzvalidierung wechseln die Rollen der Datenblöcke zwischen Training und Validierung. Beim Bootstrapping entstehen durch Ziehen mit Zurücklegen neue Stichproben, mit denen sich die Streuung einer Kennzahl untersuchen lässt.

**[Cross-Validation](evaluate/cross_validation.html)** – *Wie liefert Kreuzvalidierung eine robuste Schätzung der Modellgüte?* K-Fold, Stratified K-Fold, Leave-One-Out und Time Series Split.

**[Bootstrapping](evaluate/bootstrapping.html)** – *Wie quantifiziert Resampling die Unsicherheit einer Schätzung?* Resampling-Verfahren zur Berechnung von Konfidenzintervallen und Modellunsicherheit.

## Overfitting vermeiden

**[Overfitting](evaluate/overfitting.html)** – *Woran wird Overfitting erkannt und wie wird es verhindert?* Learning Curves, Bias-Variance Tradeoff und praktische Gegenmaßnahmen.

**[Regularisierung](evaluate/regularisierung.html)** – Wie lässt sich die Anpassung an zufällige Schwankungen begrenzen? Vergleichen Sie L1, L2 und Elastic Net.

## Hyperparameter optimieren

**[Hyperparameter-Tuning](evaluate/hyperparameter_tuning.html)** – Welche Einstellungen liefern bei derselben Validierung die besten Ergebnisse? Vergleichen Sie Grid Search, Random Search und bayessche Optimierung.
