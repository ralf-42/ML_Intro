---
layout: default
title: Daten vorbereiten
parent: Konzepte
nav_order: 2
has_children: true
has_toc: false
description: Datenaufbereitung für Machine Learning
---

# Daten vorbereiten

In der Phase **Prepare** wird aus den Rohdaten eine Eingabe für das Modell. Welche Schritte nötig sind, hängt von den Merkmalen und vom gewählten Verfahren ab.

## Lesepfad

Beginnen Sie mit der Datentrennung. Wählen Sie anschließend die Schritte aus, die Ihre Merkmale und das Modell erfordern. Passen Sie die Transformationen nur an den Trainingsdaten an.

| Schritt | Entscheidung |
|---|---|
| 1. [Train-Test-Split](prepare/train_test_split.html) | Welche Fälle müssen für die abschließende Prüfung zurückbleiben? |
| 2. [Prepare nach Modell](prepare/prepare_nach_modell.html) | Welche Vorverarbeitung benötigt das gewählte Verfahren? |
| 3. [Missing Values](prepare/missing_values.html) | Wann sind Löschen, einfache Imputation oder ein Verfahren mit Nachbarn sinnvoll? |
| 4. [Kodierung](prepare/kodierung_kategorialer_daten.html) | Haben die Kategorien eine Reihenfolge? Vergleichen Sie Ordinal-, One-Hot- und Target-Encoding. |
| 5. [Skalierung](prepare/skalierung.html) | Wie wirken sich Einheiten auf Abstände aus? Vergleichen Sie StandardScaler und MinMaxScaler. |
| 6. [Outlier](prepare/outlier.html) | Sind auffällige Werte Fehler oder wichtige Fälle? Prüfen Sie Z-Score, IQR und Isolation Forest. |
| 7. [Feature Engineering](prepare/feature-engineering.html) | Welche zusätzlichen Merkmale lassen sich schon zum Vorhersagezeitpunkt bestimmen? |
