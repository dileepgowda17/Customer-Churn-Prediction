from flask import Flask, render_template, request, redirect, session, jsonify, send_file, flash, url_for, abort
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import pandas as pd
import pickle
import os
import io
import joblib
import csv
import json
import numpy as np
from datetime import datetime, timedelta
from functools import wraps


app = Flask(__name__)
app.secret_key = os.environ.get("CHURN_SECRET_KEY", "enterprise_secret_key_v2_prod_change_me")
app.permanent_session_lifetime = timedelta(hours=8)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

# ================= ENSURE FOLDERS =================
os.makedirs("models", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

# ================= LOAD ORIGINAL MODEL (NEVER MODIFY) =================
with open("active_model.txt", "r") as f:
    model_path = f.read().strip()

model = joblib.load(model_path)
MODEL_PATHS = {
    "lr": "models/model_lr.pkl",
    "rf": "models/model_rf.pkl",
    "dt": "models/model_dt.pkl",
    "latest": "models/model_v20260606_194754.pkl"
}
try:
    model_columns = pickle.load(open("model_columns.pkl", "rb"))
except Exception:
    model_columns = [
        'Age', 'Tenure in Months', 'Monthly Charge', 'Gender_Male',
        'Senior Citizen_Yes', 'Married_Yes', 'Dependents_Yes',
        'Phone Service_Yes', 'Internet Service_Yes',
        'Contract_One Year', 'Contract_Two Year'
    ]

# ================= FEATURE IMPORTANCE =================
def get_feature_importance():
    try:
        print("Model Type:", type(model))
        print("Feature Names:", len(model_columns))
        print("Importances:", len(model.feature_importances_))

        importances = model.feature_importances_
        feature_names = list(model_columns)

        pairs = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True
        )

        print("Feature Importance:", pairs)

        return pairs

    except Exception as e:
        print("Feature Importance Error:", e)
        return [(name, 1.0 / len(model_columns)) for name in model_columns]

# ================= BUSINESS DECISION ENGINE =================
def get_risk_level(probability):
    if probability > 75:
        return "High", "#dc2626", "🔴"
    elif probability > 50:
        return "Medium", "#f59e0b", "🟡"
    else:
        return "Low", "#16a34a", "🟢"

def get_recommended_action(risk_level):
    actions = {
        "High": "📞 Call customer immediately + offer personalized discount",
        "Medium": "📧 Send targeted retention email with loyalty rewards",
        "Low": "✅ No immediate action needed — monitor periodically"
    }
    return actions.get(risk_level, "Monitor")

def get_revenue_impact(monthly_charge):
    return round(monthly_charge * 6, 2)

def get_churn_explanation(input_data):
    reasons = []
    if input_data.get("Monthly Charge", 0) > 90:
        reasons.append(("High monthly charges", "Monthly charge exceeds $90 threshold", 0.9))
    if input_data.get("Tenure in Months", 99) < 12:
        reasons.append(("Low tenure", "Customer has been with company less than 12 months", 0.85))
    if input_data.get("Contract", "") == "Month-to-month":
        reasons.append(("Month-to-month contract", "No long-term commitment increases churn risk", 0.8))
    if input_data.get("Senior Citizen", "No") == "Yes":
        reasons.append(("Senior citizen", "Senior citizens show higher churn tendency", 0.6))
    if input_data.get("Dependents", "No") == "No":
        reasons.append(("No dependents", "Customers without dependents churn more easily", 0.5))
    if input_data.get("Internet Service", "No") == "Yes":
        reasons.append(("Has internet service", "Internet service customers may have more complaints", 0.4))
    if input_data.get("Married", "No") == "No":
        reasons.append(("Not married", "Single customers have fewer retention anchors", 0.35))
    if not reasons:
        reasons.append(("Normal profile", "No significant risk factors detected", 0.1))
    return reasons[:5]

# ================= DATABASE =================
def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS prediction_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        gender TEXT,
        age INTEGER,
        senior TEXT,
        married TEXT,
        dependents TEXT,
        tenure INTEGER,
        phone TEXT,
        internet TEXT,
        contract TEXT,
        monthly REAL,
        probability REAL,
        result TEXT,
        created_at TEXT
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT DEFAULT 'user',
        full_name TEXT,
        email TEXT,
        created_at TEXT
    )
    """)
    c.execute("SELECT COUNT(*) FROM users")
    if c.fetchone()[0] == 0:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.execute("INSERT INTO users (username, password, role, full_name, email, created_at) VALUES (?,?,?,?,?,?)",
                  ("admin", generate_password_hash("Admin@2026"), "admin", "Administrator", "admin@company.com", now))
        c.execute("INSERT INTO users (username, password, role, full_name, email, created_at) VALUES (?,?,?,?,?,?)",
                 ("analyst", generate_password_hash("Analyst2026"), "analyst", "Data Analyst", "analyst@company.com", now))
        c.execute("INSERT INTO users (username, password, role, full_name, email, created_at) VALUES (?,?,?,?,?,?)",
                 ("user", generate_password_hash("User@2026"), "user", "Standard User", "user@company.com", now))
    else:
        # One-time migration: hash any legacy plaintext passwords in-place
        rows = c.execute("SELECT id, password FROM users").fetchall()
        for r in rows:
            pw = r["password"] or ""
            # Werkzeug hashes always contain a method prefix like 'pbkdf2:' or 'scrypt:'
            if not (pw.startswith("pbkdf2:") or pw.startswith("scrypt:") or pw.startswith("argon2")):
                c.execute("UPDATE users SET password=? WHERE id=?", (generate_password_hash(pw or "changeme"), r["id"]))
    conn.commit()
    conn.close()

init_db()

# ================= AUTH =================
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect("/")
        return f(*args, **kwargs)
    return decorated

def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if "user" not in session:
                return redirect("/")
            if session.get("role") not in roles:
                flash("Access denied. Insufficient permissions.", "error")
                return redirect("/dashboard")
            return f(*args, **kwargs)
        return decorated
    return decorator

# ================= LOGIN =================
@app.route("/")
def home():
    if "user" in session:
        return redirect("/dashboard")
    return render_template("login.html")

@app.route("/login", methods=["POST"])
def login():
    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""
    if not username or not password:
        return render_template("login.html", error="Username and password are required")
    try:
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        conn.close()
        if user and check_password_hash(user["password"] or "", password):
            session.permanent = True
            session["user"] = user["username"]
            session["role"] = user["role"]
            session["full_name"] = user["full_name"] or user["username"]
            return redirect("/dashboard")
    except Exception:
        pass
    return render_template("login.html", error="Invalid credentials")

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ================= USER MANAGEMENT =================
@app.route("/users")
@role_required("admin")
def manage_users():
    conn = get_db()
    users = conn.execute("SELECT * FROM users ORDER BY id").fetchall()
    conn.close()
    return render_template("users.html", users=users)

@app.route("/users/add", methods=["POST"])
@role_required("admin")
def add_user():
    try:
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        role = (request.form.get("role") or "user").strip().lower()
        if role not in ("admin", "analyst", "user"):
            flash("Invalid role.", "error")
            return redirect("/users")
        if not username or not password:
            flash("Username and password are required.", "error")
            return redirect("/users")
        conn = get_db()
        conn.execute("INSERT INTO users (username, password, role, full_name, email, created_at) VALUES (?,?,?,?,?,?)",
                     (username, generate_password_hash(password), role,
                      request.form.get("full_name",""), request.form.get("email",""),
                      datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.commit()
        conn.close()
        flash("User created successfully!", "success")
    except sqlite3.IntegrityError:
        flash("Username already exists!", "error")
    except Exception as e:
        flash(f"Error: {str(e)}", "error")
    return redirect("/users")

@app.route("/users/delete/<int:uid>")
@role_required("admin")
def delete_user(uid):
    try:
        conn = get_db()
        conn.execute("DELETE FROM users WHERE id=?", (uid,))
        conn.commit()
        conn.close()
        flash("User deleted.", "success")
    except Exception as e:
        flash(f"Error: {str(e)}", "error")
    return redirect("/users")

# ================= DASHBOARD =================
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html")

@app.route("/api/dashboard-data")
@login_required
def dashboard_data():
    try:
        conn = get_db()
        c = conn.cursor()
        total = c.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        high = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability > 75").fetchone()[0]
        medium = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability BETWEEN 50 AND 75").fetchone()[0]
        low = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability < 50").fetchone()[0]
        churned = c.execute("SELECT COUNT(*) FROM prediction_history WHERE result='High Risk'").fetchone()[0]
        churn_rate = round((churned / total) * 100, 2) if total > 0 else 0
        avg_monthly = c.execute("SELECT COALESCE(AVG(monthly),0) FROM prediction_history").fetchone()[0]
        total_risk_revenue = c.execute("SELECT COALESCE(SUM(monthly * 6),0) FROM prediction_history WHERE probability > 50").fetchone()[0]
        recent = c.execute("SELECT name, probability, result, created_at FROM prediction_history ORDER BY id DESC LIMIT 5").fetchall()
        alerts = c.execute("SELECT id, name, probability, monthly, created_at FROM prediction_history WHERE result='High Risk' OR probability > 75 ORDER BY probability DESC LIMIT 10").fetchall()
        contracts = c.execute("SELECT contract, COUNT(*) FROM prediction_history GROUP BY contract").fetchall()
        trend = c.execute("SELECT substr(created_at,1,7) as month, COUNT(*), SUM(CASE WHEN result='High Risk' THEN 1 ELSE 0 END) FROM prediction_history GROUP BY substr(created_at,1,7) ORDER BY month").fetchall()
        conn.close()
        return jsonify({
            "total": total, "high": high, "medium": medium, "low": low,
            "churned": churned, "active": total - churned, "churn_rate": churn_rate,
            "avg_monthly": round(avg_monthly, 2),
            "total_risk_revenue": round(total_risk_revenue, 2),
            "recent": [{"name": r[0], "probability": r[1], "result": r[2], "date": r[3]} for r in recent],
            "alerts": [{"id": a[0], "name": a[1], "probability": a[2], "monthly": a[3], "date": a[4]} for a in alerts],
            "contracts": [{"label": c[0], "count": c[1]} for c in contracts],
            "trend": [{"month": t[0], "total": t[1], "churned": t[2]} for t in trend]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= ANALYTICS =================
@app.route("/analytics")
@role_required("admin", "analyst")
def analytics():
    return render_template("analytics.html")

@app.route("/api/analytics-data")
@role_required("admin", "analyst")
def analytics_data():
    try:
        conn = get_db()
        c = conn.cursor()
        high = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability > 75").fetchone()[0]
        medium = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability BETWEEN 50 AND 75").fetchone()[0]
        low = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability < 50").fetchone()[0]
        contracts = c.execute("SELECT contract, COUNT(*), SUM(CASE WHEN result='High Risk' THEN 1 ELSE 0 END) FROM prediction_history GROUP BY contract").fetchall()
        genders = c.execute("SELECT gender, COUNT(*), SUM(CASE WHEN result='High Risk' THEN 1 ELSE 0 END) FROM prediction_history GROUP BY gender").fetchall()
        tenure_buckets = c.execute("""
            SELECT CASE WHEN tenure < 12 THEN '0-12' WHEN tenure < 24 THEN '12-24' WHEN tenure < 36 THEN '24-36' ELSE '36+' END as bucket,
            COUNT(*), SUM(CASE WHEN result='High Risk' THEN 1 ELSE 0 END)
            FROM prediction_history GROUP BY bucket ORDER BY bucket
        """).fetchall()
        importance = get_feature_importance()
        conn.close()
        return jsonify({
            "risk": {"high": high, "medium": medium, "low": low},
            "contracts": [{"label": c[0], "total": c[1], "churned": c[2]} for c in contracts],
            "genders": [{"label": g[0], "total": g[1], "churned": g[2]} for g in genders],
            "tenure": [{"label": t[0], "total": t[1], "churned": t[2]} for t in tenure_buckets],
            "importance": [{"feature": i[0], "score": round(i[1], 4)} for i in importance[:10]]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= PREDICTION =================
@app.route("/prediction")
@login_required
def prediction():
    result = session.pop("prediction_result", None)
    return render_template("prediction.html", pred=result)

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        name = request.form["name"]
        gender = request.form["gender"]
        age = int(request.form["age"])
        senior = request.form["senior"]
        married = request.form["married"]
        dependents = request.form["dependents"]
        tenure = int(request.form["tenure"])
        phone = request.form["phone"]
        internet = request.form["internet"]
        contract = request.form["contract"]
        monthly = float(request.form["monthly"])

        input_data = {
            "Gender": gender, "Age": age, "Senior Citizen": senior,
            "Married": married, "Dependents": dependents,
            "Tenure in Months": tenure, "Phone Service": phone,
            "Internet Service": internet, "Contract": contract,
            "Monthly Charge": monthly
        }

        df = pd.DataFrame([input_data])
        df = pd.get_dummies(df, drop_first=True)
        df = df.reindex(columns=model_columns, fill_value=0)

        selected_model = request.form.get("model_type", "latest")

        loaded_model = joblib.load(MODEL_PATHS[selected_model])     
        prediction_val = loaded_model.predict(df)[0]
        probability = round(loaded_model.predict_proba(df)[0][1] * 100,2)
        result = "High Risk" if prediction_val == 1 else "Low Risk"
        risk_level, risk_color, risk_icon = get_risk_level(probability)
        action = get_recommended_action(risk_level)
        revenue_impact = get_revenue_impact(monthly)
        reasons = get_churn_explanation(input_data)

        conn = get_db()
        conn.execute("""
            INSERT INTO prediction_history
            (name, gender, age, senior, married, dependents, tenure, phone, internet, contract, monthly, probability, result, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (name, gender, age, senior, married, dependents, tenure, phone, internet, contract, monthly, probability, result, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.commit()
        conn.close()

        session["prediction_result"] = {
            "name": name, "probability": probability, "result": result,
            "risk_level": risk_level, "risk_color": risk_color, "risk_icon": risk_icon,
            "action": action, "revenue_impact": revenue_impact,
            "reasons": [(r[0], r[1], r[2]) for r in reasons],
            "input": input_data
        }
    except Exception as e:
        flash(f"Prediction error: {str(e)}", "error")
    return redirect("/prediction")

# ================= BULK CSV =================
@app.route("/bulk_upload", methods=["POST"])
@login_required
def bulk_upload():
    try:
        file = request.files.get("file")
        if not file:
            flash("No file selected.", "error")
            return redirect("/history")
        original_df = pd.read_csv(file)
        encoded_df = pd.get_dummies(original_df, drop_first=True)
        encoded_df = encoded_df.reindex(columns=model_columns, fill_value=0)
        predictions = model.predict(encoded_df)
        probabilities = model.predict_proba(encoded_df)[:, 1] * 100
        conn = get_db()
        for i in range(len(original_df)):
            result = "High Risk" if predictions[i] == 1 else "Low Risk"
            conn.execute("""
                INSERT INTO prediction_history (name,gender,age,senior,married,dependents,tenure,phone,internet,contract,monthly,probability,result,created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (str(original_df.iloc[i].get("Name","")), str(original_df.iloc[i]["Gender"]),
                  int(original_df.iloc[i]["Age"]), str(original_df.iloc[i]["Senior Citizen"]),
                  str(original_df.iloc[i]["Married"]), str(original_df.iloc[i]["Dependents"]),
                  int(original_df.iloc[i]["Tenure in Months"]), str(original_df.iloc[i]["Phone Service"]),
                  str(original_df.iloc[i]["Internet Service"]), str(original_df.iloc[i]["Contract"]),
                  float(original_df.iloc[i]["Monthly Charge"]), round(float(probabilities[i]), 2),
                  result, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.commit()
        conn.close()
        flash(f"Successfully processed {len(original_df)} records!", "success")
    except Exception as e:
        flash(f"Upload error: {str(e)}", "error")
    return redirect("/history")

# ================= HISTORY =================
@app.route("/history")
@login_required
def history():
    try:
        conn = get_db()
        rows = conn.execute("SELECT * FROM prediction_history ORDER BY id DESC").fetchall()
        conn.close()
    except Exception:
        rows = []
    return render_template("history.html", rows=rows)

# ================= CUSTOMER PROFILE =================
@app.route("/customer/<int:cid>")
@login_required
def customer_profile(cid):
    try:
        conn = get_db()
        customer = conn.execute("SELECT * FROM prediction_history WHERE id=?", (cid,)).fetchone()
        history = conn.execute("SELECT id, probability, result, created_at FROM prediction_history WHERE name=? ORDER BY id DESC", (customer["name"],)).fetchall()
        conn.close()
        if not customer:
            flash("Customer not found.", "error")
            return redirect("/history")
        prob = customer["probability"]
        risk_level, risk_color, risk_icon = get_risk_level(prob)
        action = get_recommended_action(risk_level)
        revenue_impact = get_revenue_impact(customer["monthly"])
        input_data = {
            "Monthly Charge": customer["monthly"], "Tenure in Months": customer["tenure"],
            "Contract": customer["contract"], "Senior Citizen": customer["senior"],
            "Dependents": customer["dependents"], "Internet Service": customer["internet"],
            "Married": customer["married"]
        }
        reasons = get_churn_explanation(input_data)
        return render_template("customer.html", c=customer, risk_level=risk_level, risk_color=risk_color,
                             risk_icon=risk_icon, action=action, revenue_impact=revenue_impact,
                             reasons=reasons, history=history)
    except Exception as e:
        flash(f"Error: {str(e)}", "error")
        return redirect("/history")

# ================= ALERTS =================
@app.route("/alerts")
@login_required
def alerts_page():
    return render_template("alerts.html")

@app.route("/api/alerts-data")
@login_required
def alerts_data():
    try:
        conn = get_db()
        alerts = conn.execute("""
            SELECT id, name, probability, monthly, contract, created_at
            FROM prediction_history WHERE probability > 75
            ORDER BY probability DESC LIMIT 50
        """).fetchall()
        conn.close()
        return jsonify({
            "alerts": [{
                "id": a["id"], "name": a["name"], "probability": a["probability"],
                "monthly": a["monthly"], "contract": a["contract"],
                "revenue_impact": round(a["monthly"] * 6, 2),
                "action": get_recommended_action("High"),
                "date": a["created_at"]
            } for a in alerts]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= EXPORT =================
@app.route("/export/csv")
@login_required
def export_csv():
    try:
        conn = get_db()
        rows = conn.execute("SELECT * FROM prediction_history ORDER BY id DESC").fetchall()
        conn.close()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID","Name","Gender","Age","Senior","Married","Dependents","Tenure","Phone","Internet","Contract","Monthly","Probability","Result","Date"])
        for r in rows:
            writer.writerow([r["id"],r["name"],r["gender"],r["age"],r["senior"],r["married"],r["dependents"],r["tenure"],r["phone"],r["internet"],r["contract"],r["monthly"],r["probability"],r["result"],r["created_at"]])
        output.seek(0)
        return send_file(io.BytesIO(output.getvalue().encode()), mimetype="text/csv",
                        as_attachment=True, download_name=f"predictions_{datetime.now().strftime('%Y%m%d')}.csv")
    except Exception as e:
        flash(f"Export error: {str(e)}", "error")
        return redirect("/dashboard")

@app.route("/export/pdf")
@login_required
def export_report():
    try:
        conn = get_db()
        c = conn.cursor()
        total = c.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        high = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability > 75").fetchone()[0]
        medium = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability BETWEEN 50 AND 75").fetchone()[0]
        low = c.execute("SELECT COUNT(*) FROM prediction_history WHERE probability < 50").fetchone()[0]
        total_risk = c.execute("SELECT COALESCE(SUM(monthly * 6),0) FROM prediction_history WHERE probability > 50").fetchone()[0]
        conn.close()
        report = f"""CUSTOMER CHURN PREDICTION REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*50}

SUMMARY
-------
Total Predictions: {total}
High Risk (>75%): {high}
Medium Risk (50-75%): {medium}
Low Risk (<50%): {low}
Churn Rate: {round((high/total)*100,2) if total > 0 else 0}%
Total Revenue at Risk: ₹{round(total_risk, 2):,.2f}

RECOMMENDATIONS
---------------
- High Risk customers need immediate phone outreach
- Medium Risk customers should receive retention emails
- Monitor Low Risk customers quarterly
"""
        return send_file(io.BytesIO(report.encode()), mimetype="text/plain",
                        as_attachment=True, download_name=f"churn_report_{datetime.now().strftime('%Y%m%d')}.txt")
    except Exception as e:
        flash(f"Report error: {str(e)}", "error")
        return redirect("/dashboard")

# ================= MODEL COMPARISON (FIXED) =================
@app.route("/model-comparison")
@role_required("admin")
def model_comparison():
    return render_template("model_comparison.html")

@app.route("/api/train-models", methods=["POST"])
@role_required("admin")
def train_models():
    """Train comparison models WITHOUT touching original model.pkl"""

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        import joblib

        os.makedirs("models", exist_ok=True)

        df = pd.read_csv("churn.csv")

        df = df[[
            "Gender",
            "Age",
            "Senior Citizen",
            "Married",
            "Dependents",
            "Tenure in Months",
            "Phone Service",
            "Internet Service",
            "Contract",
            "Monthly Charge",
            "Churn Label"
        ]]

        # Clean churn labels
        df["Churn Label"] = (
            df["Churn Label"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        # Convert to numeric
        df["Churn Label"] = df["Churn Label"].map({
            "yes": 1,
            "no": 0
        })

        # Remove invalid rows
        df = df.dropna(subset=["Churn Label"])

        df = pd.get_dummies(df, drop_first=True)

        X = df.drop("Churn Label", axis=1)
        y = df["Churn Label"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        results = []

        models_to_train = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42)
        }

        filenames = {
            "Logistic Regression": "models/model_lr.pkl",
            "Random Forest": "models/model_rf.pkl",
            "Decision Tree": "models/model_dt.pkl"
        }

        for name, mdl in models_to_train.items():
            mdl.fit(X_train, y_train)

            preds = mdl.predict(X_test)

            results.append({
                "name": name,
                "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
                "precision": round(precision_score(y_test, preds, zero_division=0) * 100, 2),
                "recall": round(recall_score(y_test, preds, zero_division=0) * 100, 2),
                "f1": round(f1_score(y_test, preds, zero_division=0) * 100, 2)
            })

            joblib.dump(mdl, filenames[name])

        orig_preds = model.predict(
            X_test.reindex(columns=model_columns, fill_value=0)
        )

        results.insert(0, {
            "name": "Original Model (RF)",
            "accuracy": round(accuracy_score(y_test, orig_preds) * 100, 2),
            "precision": round(precision_score(y_test, orig_preds, zero_division=0) * 100, 2),
            "recall": round(recall_score(y_test, orig_preds, zero_division=0) * 100, 2),
            "f1": round(f1_score(y_test, orig_preds, zero_division=0) * 100, 2)
        })

        return jsonify({
            "status": "success",
            "results": results
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

# ================= SAFE RETRAINING =================
@app.route("/retrain")
@role_required("admin")
def retrain_page():
    return render_template("retrain.html")

@app.route("/api/retrain", methods=["POST"])
@role_required("admin")
def retrain_model():
    """Train a NEW model from uploaded data. NEVER overwrites model.pkl."""

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score
        import joblib

        file = request.files.get("file")

        if not file:
            return jsonify({
                "status": "error",
                "message": "No file uploaded"
            }), 400

        df = pd.read_csv(file)

        required_cols = [
            "Gender",
            "Age",
            "Senior Citizen",
            "Married",
            "Dependents",
            "Tenure in Months",
            "Phone Service",
            "Internet Service",
            "Contract",
            "Monthly Charge",
            "Churn Label"
        ]

        missing = [c for c in required_cols if c not in df.columns]

        if missing:
            return jsonify({
                "status": "error",
                "message": f"Missing columns: {', '.join(missing)}"
            }), 400

        df = df[required_cols]

        # Clean churn labels
        df["Churn Label"] = (
            df["Churn Label"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        # Convert to numeric
        df["Churn Label"] = df["Churn Label"].map({
            "yes": 1,
            "no": 0
        })

        # Remove invalid rows
        df = df.dropna(subset=["Churn Label"])

        df = pd.get_dummies(df, drop_first=True)

        # Maintain feature consistency
        for col in model_columns:
            if col not in df.columns:
                df[col] = 0

        X = df.reindex(columns=model_columns, fill_value=0)
        y = df["Churn Label"]

        # Validate dataset
        if y.nunique() < 2:
            return jsonify({
                "status": "error",
                "message": "Dataset must contain both Yes and No churn labels"
            }), 400

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        new_model =RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight="balanced"
)

        new_model.fit(X_train, y_train)

        acc = round(
            accuracy_score(y_test, new_model.predict(X_test)) * 100,
            2
        )

        os.makedirs("models", exist_ok=True)

        version = datetime.now().strftime("%Y%m%d_%H%M%S")

        filename = f"models/model_v{version}.pkl"

        joblib.dump(new_model, filename)

        return jsonify({
            "status": "success",
            "accuracy": acc,
            "filename": filename,
            "samples": len(df)
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500
        return jsonify({"status": "error", "message": str(e)}), 500

# ================= EXPLAINABILITY PAGE =================
@app.route("/explainability")
@role_required("admin", "analyst")
def explainability():
    return render_template("explainability.html")

if __name__ == "__main__":
    app.run(debug=True)
