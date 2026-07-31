# CO2 Emission Prediction API (FastAPI)

A lightweight **FastAPI** service that predicts vehicle **CO2 emissions** from a few engine/fuel features. The model is served with **TensorFlow/Keras**, and input/output scaling is handled with **scikit-learn** scalers saved as `.pkl`.

> **Status:** Inference API working locally, Swagger UI available at `/docs`.

---

## Features

- Fast inference API with **FastAPI** + **Uvicorn**
- Automatic API docs via **Swagger UI**
- Strict request validation with **Pydantic**
- Clean separation of concerns: API layer vs. prediction logic
- Model + scalers loaded from project files (no hard-coded absolute paths)

---

## Project Structure

```text
co2_fastapi_app/
├─ app/
│  ├─ __init__.py
│  ├─ main.py          # FastAPI app + routes
│  ├─ predictor.py     # Model/scaler loading + predict()
│  └─ schemas.py       # Pydantic request/response models
├─ co2_model.keras     # Trained Keras model
├─ scaler_x.pkl        # Input scaler
├─ scaler_y.pkl        # Output scaler (if used)
├─ requirements.txt
└─ README.md
```

---

## Requirements

- Python **3.10+** recommended
- Works on Windows / Linux / macOS (CPU). GPU support depends on your CUDA/driver stack.

---

## Setup (Local)

### 1) Clone the repository

```bash
git clone <YOUR_REPO_URL>
cd co2_fastapi_app
```

### 2) Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

If your PowerShell execution policy blocks activation, you can run Uvicorn using the venv Python directly:
```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Run the API

```bash
uvicorn app.main:app --reload
```

Open:
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

---

## API Usage

### Endpoint

- **POST** `/predict`

### Example Request

```json
{
  "engine_size": 2.4,
  "cylinders": 4,
  "fuel_consumption": 9.5
}
```

### Example Response

```json
{
  "co2_prediction": 197.88
}
```

---

## Notes / Troubleshooting

- **TensorFlow oneDNN logs** may appear in the console. These are usually non-fatal performance/info messages.
- You may see a scikit-learn warning about **feature names** if the scaler was fitted with a DataFrame but prediction uses NumPy arrays. This does not affect prediction values.

---

## Deployment Tips

For a more reproducible deployment:
- Pin exact package versions in `requirements.txt`
- Consider adding Docker support (Dockerfile + `docker compose`) for consistent behavior across systems

---

## License

Choose a license (MIT/Apache-2.0/GPL-3.0) and add a `LICENSE` file.
