
import os
import sqlite3
import csv
import io
import logging

from pathlib import Path
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    Response,
    jsonify,
    url_for
)

import numpy as np
from sklearn.linear_model import LogisticRegression

# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# Support both possible HTML file locations
if not (TEMPLATE_DIR / "index.html").is_file():
    if (BASE_DIR / "index.html").is_file():
        TEMPLATE_DIR = BASE_DIR

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR)
)

logging.basicConfig(level=logging.INFO)

DB = os.getenv(
    "DB_PATH",
    str(BASE_DIR / "patients.db")
)

Path(DB).parent.mkdir(parents=True, exist_ok=True)

app.logger.info("Application directory: %s", BASE_DIR)
app.logger.info("Template directory: %s", TEMPLATE_DIR)
app.logger.info(
    "index.html exists: %s",
    (TEMPLATE_DIR / "index.html").is_file()
)

if not (TEMPLATE_DIR / "index.html").is_file():
    app.logger.error("Frontend template index.html not found")

# ==========================================
# 2. MACHINE LEARNING MODEL
# ==========================================

rng = np.random.default_rng(42)

X = np.column_stack([
    rng.integers(18, 91, 3000),
    rng.integers(1, 22, 3000),
    rng.integers(0, 6, 3000)
])

probabilities = 1 / (
    1 + np.exp(
        -(
            -4
            + X[:, 0] * 0.025
            + X[:, 1] * 0.08
            + X[:, 2] * 0.45
        )
    )
)

y = rng.binomial(1, probabilities)

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X, y)

app.logger.info("Synthetic AI model trained successfully")

# ==========================================
# 3. DATABASE CONNECTION
# ==========================================

def db():
    connection = sqlite3.connect(
        DB,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    return connection


def init_database():

    connection = db()

    try:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS patients (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    stay INTEGER NOT NULL,
                    prior INTEGER NOT NULL,
                    appointment TEXT DEFAULT ''
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY
                )
            """)

            seeded = connection.execute(
                "SELECT 1 FROM metadata WHERE key = 'seed'"
            ).fetchone()

            if not seeded:

                demo_patients = [
                    (
                        f"Demo Patient {i + 1:02}",
                        int(age),
                        int(stay),
                        int(prior),
                        ""
                    )
                    for i, (age, stay, prior)
                    in enumerate(X[:24])
                ]

                connection.executemany("""
                    INSERT INTO patients
                    (name, age, stay, prior, appointment)
                    VALUES (?, ?, ?, ?, ?)
                """, demo_patients)

                connection.execute(
                    "INSERT INTO metadata VALUES ('seed')"
                )

    finally:
        connection.close()

    app.logger.info("Database initialized successfully")


init_database()

# ==========================================
# 4. AI PREDICTION FUNCTION
# ==========================================

def predict_score(age, stay, prior):

    features = np.array([
        [age, stay, prior]
    ])

    probability = model.predict_proba(
        features
    )[0, 1]

    return round(float(probability) * 100)

# ==========================================
# 5. MAIN DASHBOARD
# ==========================================

@app.get("/")
def home():

    if not (TEMPLATE_DIR / "index.html").is_file():

        app.logger.error(
            "Missing template: %s",
            TEMPLATE_DIR / "index.html"
        )

        return (
            "MediFlow AI backend is running, "
            "but templates/index.html is missing. "
            "Please check your GitHub repository.",
            500
        )

    connection = db()

    try:
        rows = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM patients ORDER BY id DESC"
            )
        ]

    finally:
        connection.close()

    for row in rows:

        row["score"] = predict_score(
            row["age"],
            row["stay"],
            row["prior"]
        )

    average_stay = round(
        sum(row["stay"] for row in rows)
        / max(1, len(rows)),
        1
    )

    priority_patients = sum(
        row["score"] >= 50
        for row in rows
    )

    appointments = sum(
        bool(row["appointment"])
        for row in rows
    )

    return render_template(
        "index.html",
        rows=rows,
        avg=average_stay,
        priority=priority_patients,
        appointments=appointments
    )

# ==========================================
# 6. ADD AND UPDATE PATIENT
# ==========================================

@app.post("/save")
def save():

    try:

        name = request.form.get(
            "name", ""
        ).strip()

        age = int(request.form["age"])
        stay = int(request.form["stay"])
        prior = int(request.form["prior"])

        appointment = request.form.get(
            "appointment", ""
        )

        ident = request.form.get(
            "id", ""
        ).strip()

        if ident:
            ident = int(ident)
            if ident <= 0:
                raise ValueError()

        if (
            not name
            or len(name) > 80
            or not 18 <= age <= 120
            or not 1 <= stay <= 365
            or not 0 <= prior <= 100
        ):
            raise ValueError()

    except (ValueError, KeyError):

        return "Invalid demo patient record.", 400

    connection = db()

    try:
        with connection:

            if ident:

                connection.execute("""
                    UPDATE patients
                    SET name = ?,
                        age = ?,
                        stay = ?,
                        prior = ?,
                        appointment = ?
                    WHERE id = ?
                """, (
                    name,
                    age,
                    stay,
                    prior,
                    appointment,
                    ident
                ))

            else:

                connection.execute("""
                    INSERT INTO patients
                    (name, age, stay, prior, appointment)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    name,
                    age,
                    stay,
                    prior,
                    appointment
                ))

    finally:
        connection.close()

    return redirect(url_for("home"))

# ==========================================
# 7. DELETE PATIENT
# ==========================================

@app.post("/delete/<int:ident>")
def delete(ident):

    connection = db()

    try:
        with connection:

            connection.execute(
                "DELETE FROM patients WHERE id = ?",
                (ident,)
            )

    finally:
        connection.close()

    return redirect(url_for("home"))

# ==========================================
# 8. CSV EXPORT
# ==========================================

@app.get("/export")
def export():

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "id",
        "name",
        "age",
        "stay",
        "prior",
        "appointment"
    ])

    connection = db()

    try:

        for row in connection.execute("""
            SELECT id, name, age, stay,
                   prior, appointment
            FROM patients
            ORDER BY id
        """):

            safe_values = [
                "'" + value
                if isinstance(value, str)
                and value.startswith(
                    ("=", "+", "-", "@", "\t", "\r", "\n")
                )
                else value
                for value in row
            ]

            writer.writerow(safe_values)

    finally:
        connection.close()

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=demo-patients.csv"
        }
    )

# ==========================================
# 9. HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    template_exists = (
        TEMPLATE_DIR / "index.html"
    ).is_file()

    database_ready = False

    try:
        connection = db()

        try:
            connection.execute(
                "SELECT 1 FROM patients LIMIT 1"
            )
            database_ready = True
        finally:
            connection.close()

    except sqlite3.Error:
        app.logger.exception("Database health check failed")

    ready = template_exists and database_ready

    return jsonify(
        status="ok" if ready else "error",
        application="MediFlow AI",
        template_exists=template_exists,
        database_ready=database_ready,
        ai_model="synthetic logistic regression",
        demo_mode=True
    ), 200 if ready else 503

# ==========================================
# 10. START APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )
