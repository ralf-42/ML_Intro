---
layout: default
title: Produktionsreife Anwendung
parent: Deployment
nav_order: 2
description: Praktische Anleitung für den Weg vom Jupyter Notebook zur produktionsreifen ML-Anwendung
has_toc: true
---

# Aus der Entwicklung ins Deployment
{: .no_toc }

> **Vom Notebook zur Produktion**<br>
> Eine praktische Anleitung für den Weg vom Jupyter Notebook zur produktionsreifen ML-Anwendung

---

[Deployment](../deployment.html) · [Demo erstellen](Gradio_Deployment.html) → **Anwendung vorbereiten** → [Container bauen](Docker_Deployment.html)

## Inhaltsverzeichnis
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Überblick

Das ML-Modell wurde in einem Jupyter Notebook entwickelt, trainiert und evaluiert. Für den Produktivbetrieb folgen nun die einzelnen Schritte von der Code-Extraktion bis zum Deployment.

```mermaid
flowchart LR
    A["Entwicklung\n(.ipynb)"] --> B["Vorbereitung\n(.py + Modell)"]
    B --> C["Deployment\n(Container)"]

    classDef default fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef input fill:#e0e7ff,stroke:#6366f1,stroke-width:2px,color:#1e1b4b;
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class A input;
    class C output;
```

### Deployment-Strategie zuerst festlegen

Bevor die Umsetzung startet, sollte das Ziel-Betriebsmodell festgelegt werden. So werden Architektur, Build-Prozess und Betriebsaufwand von Anfang an passend geplant.

> [!NOTE] Architektur-Entscheidung<br>
> Die gewählte Deployment-Variante beeinflusst frühzeitig Projektstruktur, CI/CD und Betriebsverantwortung.

### Übersicht Deploymentvarianten für Python (2026)

Die folgende Übersicht ordnet gängige Betriebsmodelle qualitativ nach ihrer Verbreitung in der Praxis ein:

| Variante                         | Beschreibung                                | Verbreitung (Einordnung)     | Typische Tools                              |
| -------------------------------- | ------------------------------------------- | ---------------------------- | ------------------------------------------- |
| **Containerisiert (Docker/K8s)** | Images mit Python, App und Modell-Artefakt  | Sehr verbreitet (wachsend)   | Docker, Podman, Kubernetes, Helm            |
| **PaaS/Cloud (managed)**         | Provider-managed Runtime                    | Verbreitet                   | Render, Railway, Google Cloud Run, AWS Lambda |
| **Virtuelle Umgebung (venv)**    | Server + venv + Process Manager             | Verbreitet (Bestandssysteme) | systemd, Supervisor, Gunicorn, NGINX        |
| **Standalone-Pakete**            | PyInstaller/shiv für EXEs/Archive           | Nische                       | PyInstaller, cx_Freeze, Nuitka              |
| **Bare-Metal/System**            | System-Python + pip                         | Selten (Legacy)              | apt/yum + cron/systemd                      |

**Praktische Einordnung:**
- Container sind heute der Standard für Team-Setups, reproduzierbare Builds und CI/CD.
- Managed Plattformen eignen sich für schnelle Bereitstellungen bei kleinen bis mittleren Anwendungen.
- venv-Deployments bleiben relevant für bestehende Serverlandschaften und interne Tools.
- Standalone- und Bare-Metal-Varianten sind eher Spezial- oder Legacy-Szenarien.

> [!TIP] Für Einsteiger<br>
> Für den ersten produktiven Rollout ist meist "managed" schneller. Container lohnen sich besonders bei Team-Betrieb und Portabilität.

---

## Phase 1: Notebook aufräumen

Bevor Code extrahiert wird, sollte das Notebook in Ordnung gebracht werden.

**Checkliste:**
- Alle Zellen in logischer Reihenfolge ausführbar?
- Experimenteller Code und Sackgassen entfernt?
- Hardcodierte Werte (Dateipfade, Modellpfade, Zugangsdaten) identifiziert?
- Trainierte Pipeline bzw. Modell sauber serialisiert (z. B. mit `joblib`)?
- Funktionen und Klassen sauber definiert?

**Tipp:** Den Kernel neu starten und alle Zellen von oben nach unten ausführen. Funktioniert alles fehlerfrei?

---

## Phase 2: Projektstruktur anlegen

Eine saubere Ordnerstruktur für das Projekt:

```
mein-ml-projekt/
├── models/
│   └── pipeline.joblib       # Trainierte scikit-learn-Pipeline
├── src/
│   ├── __init__.py
│   ├── main.py               # Hauptanwendung / API
│   ├── model_service.py      # Modell laden & Vorhersagen erstellen
│   └── utils.py              # Hilfsfunktionen
├── tests/
│   └── test_model_service.py
├── .env.example              # Vorlage für Umgebungsvariablen
├── .gitignore
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Phase 3: Code aus dem Notebook extrahieren

Der Code wird aus dem Notebook in Python-Module übertragen.

**Vorher (im Notebook):**
```python
# Zelle 1: Trainierte Pipeline laden (hardcodierter lokaler Pfad)
import joblib
import pandas as pd

model = joblib.load("C:/Users/name/projekt/models/pipeline.joblib")

# Zelle 5: Einzelvorhersage testen
def vorhersagen(flaeche_qm, zimmer, baujahr):
    daten = pd.DataFrame([{
        "flaeche_qm": flaeche_qm,
        "zimmer": zimmer,
        "baujahr": baujahr
    }])
    return float(model.predict(daten)[0])
```

**Nachher (src/model_service.py):**
```python
import os
from pathlib import Path
import joblib
import pandas as pd


class ModelService:
    def __init__(self, model_path: str | None = None):
        pfad = model_path or os.getenv("MODEL_PATH", "models/pipeline.joblib")
        self.model_path = Path(pfad)
        self.model = joblib.load(self.model_path)

    def predict(self, features: dict) -> float:
        """Erstellt eine Vorhersage für die übergebenen Eingabemerkmale."""
        daten = pd.DataFrame([features])
        vorhersage = self.model.predict(daten)
        return float(vorhersage[0])
```

**Was hat sich geändert?**
- Modellpfad kommt aus einer Umgebungsvariable statt hardcodiert
- Lade- und Vorhersagelogik sind in einer Klasse organisiert
- Die trainierte Pipeline wird beim Start einmal geladen statt bei jeder Anfrage neu
- Docstring dokumentiert die Methode

---

## Phase 4: Konfiguration externalisieren

Eine `.env.example` als Vorlage:

```bash
# .env.example - Zu .env kopieren und Werte anpassen
MODEL_PATH=models/pipeline.joblib
LOG_LEVEL=INFO
API_TOKEN=optionaler-zugriffstoken
```

Die Variablen werden in der Anwendung geladen:

```python
# src/main.py (einfaches Skript-Beispiel)
from dotenv import load_dotenv
load_dotenv()  # Lädt .env automatisch

from src.model_service import ModelService


def main():
    service = ModelService()
    beispiel = {"flaeche_qm": 85.0, "zimmer": 3, "baujahr": 2012}
    preis = service.predict(beispiel)
    print(f"Geschätzter Preis: {preis:.2f}")


if __name__ == "__main__":
    main()
```

**Wichtig:** `.env` muss in `.gitignore` eingetragen werden – Zugangsdaten und lokale Konfiguration gehören nicht ins Repository!

> [!WARNING] Security-Baseline<br>
> Secrets und Zugangsdaten niemals in Code, Notebooks oder Commit-Historie speichern. Im Zweifel betroffene Tokens sofort rotieren.

---

## Phase 5: Abhängigkeiten dokumentieren

Die `requirements.txt` enthält alle benötigten Pakete:

```txt
scikit-learn>=1.5.0
joblib>=1.4.0
pandas>=2.2.0
python-dotenv>=1.0.0
fastapi>=0.110.0
uvicorn>=0.29.0
```

**Tipp:** `pip freeze > requirements.txt` liefert einen Ausgangspunkt, aber die Liste sollte aufgeräumt und auf wirklich benötigte Pakete reduziert werden. Bei serialisierten `scikit-learn`-Modellen sollten Trainings- und Produktionsversionen übereinstimmen.

---

## Phase 6: Einfache Tests hinzufügen

Auch ohne tiefe Testing-Erfahrung lassen sich grundlegende Tests schreiben:

> [!SUCCESS] Mindeststandard<br>
> Schon wenige Smoke-Tests verhindern viele regressionsbedingte Ausfälle im Deployment.

```python
# tests/test_model_service.py
from unittest.mock import Mock, patch
from src.model_service import ModelService


def test_model_service_laedt_modell():
    """Testet, ob der Service mit einem gemockten Modell initialisiert wird."""
    with patch("src.model_service.joblib.load", return_value=Mock()):
        service = ModelService(model_path="models/pipeline.joblib")
        assert service.model is not None


def test_predict_gibt_float_zurueck():
    """Testet, ob predict einen numerischen Wert zurückgibt."""
    mock_model = Mock()
    mock_model.predict.return_value = [325000.0]

    with patch("src.model_service.joblib.load", return_value=mock_model):
        service = ModelService(model_path="models/pipeline.joblib")
        ergebnis = service.predict({
            "flaeche_qm": 85.0,
            "zimmer": 3,
            "baujahr": 2012
        })

        assert isinstance(ergebnis, float)
        assert ergebnis == 325000.0
```

Tests ausführen mit: `pytest tests/`

---

## Phase 7: API-Endpunkt erstellen (optional)

Wenn das Modell als Webservice laufen soll, bietet sich FastAPI an:

```python
# src/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
from src.model_service import ModelService

app = FastAPI(title="Meine ML-API")
service = ModelService()


class ImmobilienMerkmale(BaseModel):
    flaeche_qm: float
    zimmer: int
    baujahr: int


class VorhersageAntwort(BaseModel):
    geschaetzter_preis: float


@app.post("/predict", response_model=VorhersageAntwort)
def erstelle_vorhersage(merkmale: ImmobilienMerkmale):
    preis = service.predict(merkmale.model_dump())
    return VorhersageAntwort(geschaetzter_preis=preis)


@app.get("/health")
def health_check():
    return {"status": "ok"}
```

Lokal testen mit: `uvicorn src.main:app --reload`

---

## Phase 8: Containerisierung mit Docker (optional)

Wenn die Anwendung als Container betrieben werden soll, wird ein `Dockerfile` benötigt:

Eine allgemeine Einführung zu Docker im ML-Deployment steht im Dokument [Docker Deployment](Docker_Deployment.md).

> [!NOTE] Nur bei Container-Strategie<br>
> Diese Phase ist optional und nur relevant, wenn als Zielplattform Container genutzt werden.

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Abhängigkeiten installieren
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Anwendungscode und trainiertes Modell kopieren
COPY src/ ./src/
COPY models/ ./models/

# Port freigeben
EXPOSE 8000

# Anwendung starten
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Container bauen und starten:**

```bash
# Image bauen
docker build -t meine-ml-app .

# Container starten (mit Umgebungsvariablen)
docker run -p 8000:8000 \
  -e MODEL_PATH="models/pipeline.joblib" \
  -e LOG_LEVEL="INFO" \
  meine-ml-app
```

---

## Phase 9: Deployment auf der Zielplattform

Je nach Anforderung gibt es verschiedene Wege ins Deployment:

| Option | Gut für | Komplexität |
|--------|---------|-------------|
| **Hugging Face Spaces** | Demos, Prototypen | ⭐ Einfach |
| **Railway / Render** | Kleine Apps, APIs | ⭐⭐ Mittel |
| **Google Cloud Run** | Skalierbare APIs | ⭐⭐ Mittel |
| **AWS Lambda** | Event-basierte Apps | ⭐⭐⭐ Fortgeschritten |
| **Kubernetes** | Enterprise, Multi-Service | ⭐⭐⭐⭐ Komplex |

**Für Einsteiger empfohlen:** Hugging Face Spaces oder Railway bieten einfache Git-basierte Deployments.

---

## Zusammenfassung: Die Checkliste

Vor dem Go-Live sollten diese Punkte geprüft werden:

> [!WARNING] Go-Live-Regel<br>
> Kein Produktionsstart, wenn Security-, Health-Check- oder Basis-Testpunkte offen sind.

- [ ] Code aus Notebook in Module extrahiert
- [ ] Keine Secrets oder hardcodierten lokalen Pfade im Code (Konfiguration über Umgebungsvariablen)
- [ ] Trainiertes Modell-Artefakt versioniert und mit passender Paketversion reproduzierbar ladbar
- [ ] `requirements.txt` vollständig und aufgeräumt
- [ ] `.gitignore` enthält `.env`, `__pycache__`, etc.
- [ ] Grundlegende Tests vorhanden
- [ ] README erklärt Setup und Nutzung
- [ ] Docker-Image baut erfolgreich
- [ ] Health-Check-Endpunkt vorhanden
- [ ] Logging konfiguriert

---

## Typische Fehler vermeiden

**❌ Hardcodierte Pfade oder Secrets im Code**
→ Immer Umgebungsvariablen verwenden

**❌ Alle Notebook-Zellen 1:1 übernommen**
→ Zu sauberen Funktionen und Klassen refaktorieren

**❌ `pip freeze` ohne Aufräumen**
→ Nur benötigte Pakete behalten und `scikit-learn`-Version kompatibel halten

**❌ Keine Fehlerbehandlung**
→ Eingabe- und Modellfehler abfangen und sinnvolle Meldungen ausgeben

**❌ Kein Health-Check**
→ Deployment-Plattformen brauchen diesen Endpunkt

---

## Weiterführende Ressourcen


- [FastAPI Dokumentation](https://fastapi.tiangolo.com/)
- [Docker für Python-Entwickler](https://docs.docker.com/language/python/)
- [12-Factor App Prinzipien](https://12factor.net/de/)
- [scikit-learn Model Persistence](https://scikit-learn.org/stable/model_persistence.html)


---

**Version:** 1.1<br>
**Stand:** Dezember 2026<br>
**Kurs:** Machine Learning. Verstehen. Anwenden. Gestalten.
