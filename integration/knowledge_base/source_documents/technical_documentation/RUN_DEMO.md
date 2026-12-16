# Run locally (PowerShell)

```powershell
cd "C:\Users\alshy\OneDrive\Desktop\intilegnt mall"
python -m venv --system-site-packages integration\.venv
integration\.venv\Scripts\python.exe -m pip install -r integration\requirements.txt
integration\.venv\Scripts\python.exe integration\evaluate_waste.py
integration\.venv\Scripts\python.exe -m streamlit run integration\app.py
```

The checked-in `.gitignore` excludes the local virtual environment and generated run database/reports. The evaluation command runs the detector on the existing labeled test set (60 images) and writes `integration/waste_evaluation.json`; the app shows Precision, Recall, mAP@0.5 and mAP@0.5:0.95. The demo creates `integration/demo.sqlite3` on first launch. Remove that file to clear local run history. TensorFlow/Ultralytics model loading can take time. Parking requires its saved `.keras` artifact; image inference uses local model files only.
