from airflow.sdk import dag, task
from datetime import datetime, timedelta
from pathlib import Path

ARTIFACTS = Path.home() / "airflow-demo" / "artifacts"

@dag(
    dag_id="ml_retraining_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(seconds=10)
    },
    tags=["mlops", "retraining"]
)
def ml_retraining():

    @task
    def prepare_data():
        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import train_test_split
        import joblib

        ARTIFACTS.mkdir(parents=True, exist_ok=True)

        X, y = load_breast_cancer(return_X_y=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2,
            random_state=42, stratify=y
        )

        path = ARTIFACTS / "dataset.pkl"

        joblib.dump(
            (X_train, X_test, y_train, y_test), path
        )

        print(f"Training samples: {len(X_train)}")
        print(f"Evaluation samples: {len(X_test)}")

        return str(path)

    @task
    def train_baseline(data_path):
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        X_train, X_test, y_train, y_test = joblib.load(data_path)

        model = RandomForestClassifier(
            n_estimators=100, random_state=42
        )

        model.fit(X_train[:100], y_train[:100])

        path = ARTIFACTS / "baseline.pkl"
        joblib.dump(model, path)

        print("Baseline trained using 100 samples")

        return str(path)

    @task
    def retrain_model(data_path):
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        X_train, X_test, y_train, y_test = joblib.load(data_path)

        model = RandomForestClassifier(
            n_estimators=100, random_state=42
        )

        model.fit(X_train, y_train)

        path = ARTIFACTS / "candidate.pkl"
        joblib.dump(model, path)

        print(f"Candidate trained using {len(X_train)} samples")

        return str(path)

    @task
    def evaluate_models(data_path, baseline_path, candidate_path):
        import joblib
        from sklearn.metrics import accuracy_score

        X_train, X_test, y_train, y_test = joblib.load(data_path)

        baseline = joblib.load(baseline_path)
        candidate = joblib.load(candidate_path)

        old_accuracy = accuracy_score(
            y_test, baseline.predict(X_test)
        )

        new_accuracy = accuracy_score(
            y_test, candidate.predict(X_test)
        )

        print(f"Baseline accuracy: {old_accuracy:.2%}")
        print(f"Candidate accuracy: {new_accuracy:.2%}")

        return {
            "baseline": float(old_accuracy),
            "candidate": float(new_accuracy),
            "baseline_path": baseline_path,
            "candidate_path": candidate_path
        }

    @task
    def select_model(metrics):
        import shutil

        if metrics["candidate"] >= metrics["baseline"]:
            selected = metrics["candidate_path"]
            print("Candidate accepted.")
        else:
            selected = metrics["baseline_path"]
            print("Candidate rejected. Keeping baseline.")

        shutil.copyfile(
            selected, ARTIFACTS / "production_model.pkl"
        )

        print("Production model saved.")

    data = prepare_data()
    baseline = train_baseline(data)
    candidate = retrain_model(data)

    metrics = evaluate_models(data, baseline, candidate)
    select_model(metrics)

ml_retraining()
