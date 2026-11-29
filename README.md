# Sentinel — Toxic Comment Classifier (Ready to Run)

## Start on Windows / VS Code

1. Extract the entire ZIP (do not run files inside the ZIP preview).
2. Install **64-bit Python 3.13** if necessary (Python 3.12 or 3.11 is also supported by the pinned ML packages). Enable **Add Python to PATH** in the installer.
3. Open the extracted `toxic-comment-classifier` folder in VS Code, not its parent.
4. Double-click `START_WINDOWS.bat` in File Explorer, or in the VS Code terminal run:

   ```powershell
   python run.py
   ```

The launcher creates `.venv`, installs requirements on the first run, verifies the trained model, starts Streamlit and opens the browser. Internet access is needed for the initial package installation. Subsequent runs use installed dependencies. If the browser does not open, visit the local URL printed in the terminal (normally http://127.0.0.1:8501). Press Ctrl+C to stop. No model or dataset downloads and no manual training are required. If VS Code asks for a Python interpreter, select Python 3.13 or the generated `.venv/Scripts/python.exe`.

### Manual alternative (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/verify_model.py
.venv\Scripts\python.exe -m streamlit run app.py
```

The launcher avoids PowerShell activation-policy issues. If you already have Python 3.12 or 3.11, replace `-3.13` accordingly. macOS/Linux users can run `python3 run.py` from the project root.

## Included files

- `app.py`, `assets/`, `utils/`: original Streamlit interface, history and analytics.
- `data/train.csv`: the complete supplied dataset (159,571 comments; six labels).
- `model/bundle.joblib`: trained OneVsRest Linear SVM and fitted 100,000-feature TF-IDF vectorizer.
- `model/manifest.json`: model provenance, dependency versions, checksum, parity checks and held-out evaluation.
- `scripts/train_model.py`: optional reproducible training; not required for normal use.
- `notebooks/`: original training notebook with repaired dataset path, and export notebook.
- `.vscode/`: launch/task configuration; `Ctrl+Shift+B` starts the project using the default task.
- `tests/`: backend and Streamlit tests.

## Model and evaluation

The original ZIP lacked the fitted model and TF-IDF artifacts, so the supplied dataset was used to retrain the notebook's selected Linear SVM (six one-vs-rest binary classifiers). The notebook's feature settings, cleaning function and 80/20 random split were retained. The model is newly trained, not a recovered copy of the missing weights. SVM scores are decision margins, not calibrated probabilities. Held-out evaluation on 31,915 comments: exact-match accuracy 90.75%, micro F1 0.7353, macro F1 0.6175. These are dataset-specific metrics, not a guarantee of correctness for arbitrary comments.

## Optional training and testing

After running the launcher once, use the environment's Python executable to run `scripts/train_model.py` if you deliberately want to retrain. This overwrites the included model. For notebook work install `requirements-notebook.txt` in the same environment and select that kernel. To run tests, install `requirements-dev.txt` and run `python -m pytest` from the project root.

## Verification and limitations

42 backend tests passed here; the included fitted model's checksum and prediction parity were verified. The supplied dataset was retained byte for byte. The original Streamlit interface is included, but this environment could not download Streamlit, so the browser workflow and Windows launcher were not executed here. First-run dependency installation requires internet and a supported Python installation. See `verification.json` for the current verification results; `docs/original/` contains historical documents from the incoming ZIP (some instructions describe the formerly missing model and are superseded by this README).

The classifier is English-language, context-sensitive and may produce false positives/negatives. History is local in `data/history.sqlite3`, created automatically on startup. Only load trusted joblib files.
