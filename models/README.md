# models/

Put trained weights here (`.pt`, `.onnx`, `.tflite`…). This folder is git-ignored except for this file.

Suggested names used by `app/detectors/example_template.py`:

- `image_detector.pt` — authenticity classifier (AUTHENTIC / MANIPULATED / AI_GENERATED)
- `passport_detector.*` — whatever your country-extraction pipeline needs
