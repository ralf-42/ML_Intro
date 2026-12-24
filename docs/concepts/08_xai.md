---
layout: default
title: Vorhersagen erklären (XAI)
parent: Konzepte
nav_order: 8
has_children: true
description: Explainable AI - Interpretierbarkeit von ML-Modellen
---

# Vorhersagen erklären (XAI)

Erklärbare KI (*Explainable AI*, kurz XAI) hilft dabei, Vorhersagen zu untersuchen. Am Titanic-Beispiel lassen sich zwei Fragen unterscheiden.

## Einzelfall oder Gesamtmodell?

| Frage | Passende Erklärung |
|---|---|
| Welche Merkmale beeinflussen die Vorhersage für eine bestimmte Person? | Lokale Erklärung mit [SHAP](xai_erklaerbare_ki.html#shap-lokal) oder [LIME](xai_erklaerbare_ki.html#lime) – Betrachten Sie Richtung und Größe der Beiträge für diesen Fall. |
| Welche Merkmale spielen über viele Passagiere hinweg eine große Rolle? | [Globale Erklärung](xai_erklaerbare_ki.html#shap-global) – Vergleichen Sie die durchschnittlichen absoluten SHAP-Beiträge über viele Fälle. |

## Ausprobieren

Öffnen Sie die [interaktive Titanic-Erklärung]({{ '/visualisierungen/xai_shap_lime/' | relative_url }}). Stellen Sie die Merkmale eines Passagiers ein und suchen Sie im SHAP-Diagramm den stärksten Beitrag. Vergleichen Sie das Merkmal mit der Rangfolge der Permutationswichtigkeit. Diese misst, wie sich die Modellgüte verändert, wenn die Werte eines Merkmals vertauscht werden. Warum können die beiden Rangfolgen voneinander abweichen?

Die Fachseite [Erklärbare KI (XAI)](xai_erklaerbare_ki.html) vertieft die Methoden und ihre Grenzen. Das [Titanic-Projekt](../projekte.html) zeigt, wie die Erklärung die Fehleranalyse ergänzt.
