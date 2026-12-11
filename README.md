# Apache Airflow - ML Retraining Pipeline

## Overview

This project demonstrates automated machine learning
retraining using Apache Airflow and Scikit-learn.

The pipeline simulates the arrival of additional
training data, evaluates two Random Forest models,
and selects the better-performing model.

## Pipeline

1. Prepare and split the dataset.
2. Train a baseline model using 100 samples.
3. Train a candidate model using 455 samples.
4. Evaluate both models on the same test set.
5. Select and save the better-performing model.

## Technologies

- Apache Airflow 3
- Python 3.12
- Scikit-learn
- Joblib
- Ubuntu WSL2

## Airflow Features

- Directed Acyclic Graphs (DAGs)
- TaskFlow API
- Automatic task dependencies
- XCom communication
- Task retries
- Workflow scheduling and monitoring

## Installation

Requires Linux or WSL2 on Windows.

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install Airflow:

    pip install "apache-airflow==3.1.8" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.1.8/constraints-3.12.txt"

Install remaining dependencies:

    pip install -r requirements.txt

## Running the Pipeline

Clone the repository into ~/airflow-demo.

    cd ~/airflow-demo
    export AIRFLOW_HOME=$PWD/airflow
    export AIRFLOW__CORE__LOAD_EXAMPLES=False
    mkdir -p "$AIRFLOW_HOME/dags"
    cp dags/ml_retraining.py "$AIRFLOW_HOME/dags/"
    airflow standalone

Open http://localhost:8080

Enable the ml_retraining_pipeline DAG and trigger it
through the web interface or CLI.

    airflow dags unpause ml_retraining_pipeline
    airflow dags trigger ml_retraining_pipeline

## Output Artifacts

- dataset.pkl
- baseline.pkl
- candidate.pkl
- production_model.pkl

The selected model is saved locally in artifacts/.

## Limitations

This educational demonstration simulates new data
using an existing dataset. It recreates the baseline
on each run and does not implement live drift detection,
persistent model versioning or production model serving.

## Author

Malek Al Soufi
Istanbul Technical University
Artificial Intelligence and Data Engineering
