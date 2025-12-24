## MLflow + FastAPI + Docker (Wine models)

### Требования

- Linux/WSL, Python 3.10+
- Docker

### 1) Локальный запуск

- **Установка зависимостей**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- **Обучение**

Выполняем блоки в юпитере ноутбук

- После обучения в текущей директории должны появиться:
  - `best_model.pkl`
  - папка `mlruns/`

- **MLflow UI**

UI поднимается командой:
  mlflow ui --backend-store-uri file:/home/kmk/maga/mlflow_test2/mlruns --host 127.0.0.1 --port 5000

UI: `http://127.0.0.1:5000`

- **Запуск API**

Запуск (в терминале): 
```bash
uvicorn api_app:app --reload --host 127.0.0.1 --port 8000
```


### 2) Docker

**Build**

```bash
docker build -t <dockerhub_login>/ml_model_api2:latest .
```

**Run**

```bash
docker run --rm -p 8000:8000 <dockerhub_login>/ml_model_api2:latest
```

**Test**

```bash
curl -s -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features":[13.2,1.78,2.14,11.2,100,2.65,2.76,0.26,1.28,4.38,1.05,3.4,1050]}' | python3 -m json.tool
```

**Push**

```bash
docker login
docker push <dockerhub_login>/ml_model_api2:latest
```
