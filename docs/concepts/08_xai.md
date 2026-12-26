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
| Welche Merkmale beeinflussen die Vorhersage für eine bestimmte Person? | Lokale Erklärung mit [SHAP](xai_erklaerbare_ki.html#shap-lokal) oder [LIME](xai_erklaerbare_ki.html#lime) – In welche Richtung und wie stark verschiebt jedes Merkmal die Vorhersage? |
| Welche Merkmale spielen über viele Passagiere hinweg eine große Rolle? | [Globale Erklärung](xai_erklaerbare_ki.html#shap-global) – Welche Merkmale haben im Durchschnitt die größten absoluten SHAP-Beiträge? |

## Ausprobieren

Die [interaktive Titanic-Erklärung]({{ '/visualisierungen/xai_shap_lime/' | relative_url }}) erlaubt es, die Merkmale eines Passagiers zu verändern. Welches Merkmal trägt im SHAP-Diagramm am stärksten zur Vorhersage für diesen Passagier bei? Welchen Rang hat es bei der Permutationswichtigkeit? Diese misst, wie sich die Modellgüte verändert, wenn die Werte eines Merkmals vertauscht werden. Warum können die beiden Rangfolgen voneinander abweichen?

Die Fachseite [Erklärbare KI (XAI)](xai_erklaerbare_ki.html) vertieft die Methoden und ihre Grenzen.
