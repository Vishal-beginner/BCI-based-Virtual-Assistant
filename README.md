# BCI-based Virtual Assistant

A working Python prototype of a Brain-Computer Interface (BCI) virtual assistant.
It simulates multi-channel EEG, runs it through a real signal-processing and
machine-learning pipeline, and turns decoded neural intent into actions — smart
home control, email drafting, media control, wheelchair navigation, and more —
exposed through a live Flask web dashboard.

> The full source lives in [`bci_prototype-6.zip`](bci_prototype-6.zip). Extract it
> before running the project (see Setup below).

## What it does

- **Simulates EEG** for several BCI paradigms (Motor Imagery, P300, SSVEP, passive
  monitoring) instead of requiring real hardware.
- **Processes signals** with real `scipy` filtering (bandpass/notch), artifact
  rejection, and band-power feature extraction.
- **Classifies intent** with a scikit-learn RandomForest + SVM ensemble
  (10-class, confidence-calibrated).
- **Plans and executes actions** via a template-based "LLM planner" that builds
  task DAGs, run by an agent executor with dependency resolution and error
  handling.
- **Gates unsafe actions** with a confidence threshold and Isolation Forest
  anomaly detection.
- **Serves everything** through a Flask REST API + Server-Sent-Events stream and
  an interactive dashboard (`web/templates/dashboard.html`).

### Use cases implemented

| Use case | BCI paradigm | What happens |
|---|---|---|
| Smart Home Control | Motor Imagery (2-class) | Decoded MI toggles lights/fan/lock/thermostat |
| Email Composition | P300 speller + LLM | P300 selects contact/topic, planner drafts the email |
| Fatigue Monitoring | Passive θ/α band power | Theta/alpha ratio crossing a threshold adjusts ambient settings |
| Media Control | SSVEP (7–17 Hz) | Stimulus frequency maps to playback actions |
| Wheelchair Navigation | 4-class Motor Imagery | Forward/left/right/stop commands with safety-biased thresholds |
| Attention-Gated Notifications | Alpha/theta attention monitoring | Delays/queues notifications when the user is disengaged |
| Error-Related Negativity (ERN) | Fz/Cz error potential | Detects perceived mistakes and triggers automatic undo |
| Neural Biometric Auth | Resting-state EEG "brainprint" | Enrolls and verifies users from spectral/coherence features |
| Pattern Learning | Clustering of recurring brain states | Learns daily patterns and suggests/auto-triggers actions |
| Emergency Detection | Epileptiform activity monitoring | Detects seizure-like signals and triggers an emergency cascade |
| Attention-Verified Ads | P300 / engagement / encoding markers | Measures genuine attention/engagement with presented content |

### Module map

| Module | File |
|---|---|
| EEG Simulator | `core/eeg_simulator.py` |
| Signal Processor | `core/signal_processor.py` |
| Intent Detector | `core/intent_detector.py` |
| Calibration | `core/calibration.py` |
| Inference Engine | `core/inference_engine.py` |
| LLM Planner | `core/llm_planner.py` |
| Agent Executor | `core/agent_executor.py` |
| Device Controller | `core/device_controller.py` |
| Safety Module | `core/safety_module.py` |
| Pattern Learner | `core/pattern_learner.py` |
| Attention Monitor | `core/attention_monitor.py` |
| Emergency Detector | `core/emergency_detector.py` |
| Neural Auth | `core/neural_auth.py` |
| ERN Detector | `core/ern_detector.py` |
| Ad Attention Measurer | `core/ad_attention.py` |
| Wheelchair Controller | `core/wheelchair_controller.py` |
| Flask app / API | `web/app.py` |

## Requirements

- Python 3.9+ (tested on 3.11)
- pip

Python dependencies (from `bci_prototype/requirements.txt`):

```
numpy>=1.24
scipy>=1.10
scikit-learn>=1.2
flask>=2.3
joblib>=1.2
```

## Setup

```bash
# 1. Clone the repo
git clone <repo-url>
cd BCI-based-Virtual-Assistant

# 2. Extract the project source
unzip bci_prototype-6.zip
cd bci_prototype

# 3. Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt
```

## Running

```bash
python run.py
```

This trains the intent-detection model on synthetic data on startup (takes
roughly 30–60 seconds — the console will print progress per class), then
starts the Flask server. Once it logs the dashboard URL, open:

```
http://localhost:5000
```

From the dashboard you can trigger the EEG simulator, run inference, and try
each use case (smart home, email, fatigue, media, wheelchair, attention,
auth, patterns, ads, emergency) through the REST API exposed by `web/app.py`.

## Running tests

```bash
# from inside bci_prototype/, with the venv active
python -m pytest tests/
```

`tests/test_pipeline.py` exercises the full pipeline end-to-end (signal
processing → classification → safety gating → planning → execution).

## Extending to real hardware

Swap the simulator for a real acquisition stream — the rest of the pipeline
(processing, classification, planning, execution) works unchanged on real EEG:

```python
# Instead of:
from core.eeg_simulator import EEGSimulator
sim = EEGSimulator()

# Use a real LSL-based BCI stream, e.g.:
import pylsl
inlet = pylsl.StreamInlet(pylsl.resolve_stream('type', 'EEG')[0])
```
