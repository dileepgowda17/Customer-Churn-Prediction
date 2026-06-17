# Churn Prediction — Customer Churn Prediction System

## Setup
```bash
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Login Credentials (default)
- **admin / admin** — full access (Dashboard, Predict, Analytics, History, Explainability, Models, Retrain, Users)
- **analyst / analyst** — Dashboard, Predict, Analytics, History, Explainability (NO Models / Retrain / Users)
- **user / user** — Dashboard, Predict, History, Alerts only

> 🔐 Passwords are stored as **Werkzeug PBKDF2 hashes** (`generate_password_hash` / `check_password_hash`).
> Any legacy plaintext passwords already in `database.db` are auto-migrated to hashes on first startup,
> so the same credentials above continue to work. Change them via the Users page after first login.

## Security
- Werkzeug password hashing (no plaintext)
- Server-side Role-Based Access Control via `@role_required(...)` decorators
- HTTP-only, SameSite=Lax session cookies, 8-hour session lifetime
- `SECRET_KEY` reads from env var `CHURN_SECRET_KEY` (falls back to a default for local dev — set this in production!)
- Models / Retrain / Users routes are **admin-only** (analyst is explicitly blocked, both in UI and on the server)

## Architecture
- **model.pkl** → Production model (NEVER modified)
- **models/model_lr.pkl, model_rf.pkl, model_dt.pkl** → Comparison models (Models page)
- **models/model_v*.pkl** → Retrained versions (Retrain page)
- **database.db** → SQLite database (auto-created)

## Features
1. Churn Prediction with 11 features
2. Business Decision Engine (risk levels, actions, revenue impact)
3. Explainable AI (why customer may churn)
4. Model Comparison (train & compare without affecting production)
5. Safe Retraining (versioned, never overwrites model.pkl)
6. Dashboard with charts
7. High Risk Alerts
8. Customer Profiles
9. CSV/Report Export
10. Role-based access control
