# Wi-Fi Fingerprinting Indoor Localisation

A small, dependency-free baseline for indoor positioning from Wi-Fi RSSI fingerprints.

## What is implemented
- RSSI vectors are treated as fingerprints over a fixed set of access points.
- Inverse-distance weighted k-nearest-neighbour matching predicts a labelled grid location.
- Mean localisation error reports Euclidean error in grid units.
- A deterministic demo and unit tests cover fitting, prediction and error calculation.

## Run
```bash
PYTHONPATH=src python -m fingerprint.demo
```

## Tests
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Python 3.10+, standard library only. Demo fingerprints are illustrative; real deployment requires collecting calibrated RSSI samples at labelled locations.
