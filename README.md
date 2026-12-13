# MediFlow AI
Educational full-stack prototype. No real patient data. No authentication or clinical validation. Public visitors can change records. SQLite on a free Render service is ephemeral and may reset on restart or redeployment.

## Deploy
Upload the contents of this folder to a GitHub repository. On Render create a Python Web Service connected to that repository. Build: `pip install -r requirements.txt`. Start: `gunicorn app:app`. Set PYTHON_VERSION to 3.11.11. Select free instance if available. Health path: `/health`. Alternatively use the included render.yaml Blueprint.

## Local
Python 3.11: `pip install -r requirements.txt`, then `python app.py`. Open http://localhost:5000.

## Model
Logistic regression fitted to 3,000 reproducible synthetic examples. Labels sampled from a fictional logistic formula. No clinical performance claims. No external API. The score distribution is calculated from current demo records. No actual medical recommendations.
