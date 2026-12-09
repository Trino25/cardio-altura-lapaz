"""
Entrenamiento y evaluación del modelo CRISP-ML(Q)
Proyecto: Triaje de Riesgo Cardiovascular en Altura (La Paz - El Alto, Bolivia)
Dataset: Heart Disease (Cleveland) - UCI Machine Learning Repository (ID 45)
"""

import json
import os
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNAS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Casos de prueba precargados contextualizados a La Paz y El Alto
CASOS_PRUEBA = {
    "caso_1": {
        "nombre": "Caso 1: Turista en El Alto (Riesgo Alto)",
        "descripcion": (
            "Turista de 62 años recién llegado al Aeropuerto Internacional El Alto "
            "(4.150 m s. n. m.) con hipertensión, colesterol elevado, angina por esfuerzo "
            "y baja capacidad cardíaca."
        ),
        "valores": {
            "age": 62,
            "sex": 1,
            "cp": 4,
            "trestbps": 160,
            "chol": 286,
            "fbs": 0,
            "restecg": 2,
            "thalach": 108,
            "exang": 1,
            "oldpeak": 2.6,
            "slope": 2,
            "ca": 2.0,
            "thal": 7.0,
        },
    },
    "caso_2": {
        "nombre": "Caso 2: Viajero en Zona Sur (Riesgo Moderado)",
        "descripcion": (
            "Paciente de 54 años en consulta ambulatoria en La Paz (3.650 m s. n. m.) "
            "con presión arterial limítrofe, dolor torácico no anginoso y un vaso comprometido."
        ),
        "valores": {
            "age": 54,
            "sex": 1,
            "cp": 3,
            "trestbps": 140,
            "chol": 245,
            "fbs": 0,
            "restecg": 0,
            "thalach": 148,
            "exang": 0,
            "oldpeak": 1.0,
            "slope": 2,
            "ca": 1.0,
            "thal": 3.0,
        },
    },
    "caso_3": {
        "nombre": "Caso 3: Joven visitante en Sopocachi (Riesgo Bajo)",
        "descripcion": (
            "Visitante de 29 años en el centro de La Paz con signos vitales estables, "
            "sin angina inducida por esfuerzo y electrocardiograma normal."
        ),
        "valores": {
            "age": 29,
            "sex": 0,
            "cp": 2,
            "trestbps": 115,
            "chol": 185,
            "fbs": 0,
            "restecg": 0,
            "thalach": 182,
            "exang": 0,
            "oldpeak": 0.0,
            "slope": 1,
            "ca": 0.0,
            "thal": 3.0,
        },
    },
}


def obtener_recomendacion(probabilidad: float) -> dict:
    """Traduce la probabilidad del modelo en una decisión clínica concreta para La Paz / El Alto."""
    if probabilidad >= 0.70:
        return {
            "nivel": "RIESGO ALTO",
            "color": "error",
            "accion": (
                "Administrar oxígeno suplementario inmediato (4–6 L/min), mantener reposo absoluto "
                "y gestionar traslado prioritario en ambulancia al Hospital de Clínicas o al "
                "Instituto Nacional de Tórax (Miraflores) para evaluación cardiológica de urgencia."
            ),
        }
    elif probabilidad >= 0.35:
        return {
            "nivel": "RIESGO MODERADO",
            "color": "warning",
            "accion": (
                "Mantener en sala de observación durante 60 minutos con control de presión arterial "
                "y saturación de oxígeno (SpO2), brindar oxígeno de apoyo si aparece disnea y "
                "derivar a consulta cardiológica ambulatoria en un plazo máximo de 24 horas."
            ),
        }
    else:
        return {
            "nivel": "RIESGO BAJO",
            "color": "success",
            "accion": (
                "No requiere traslado de emergencia. Indicar reposo relativo, hidratación oral "
                "(agua o mate de coca), evitar actividad física intensa durante las primeras 24 horas "
                "de aclimatación a la altura y reevaluar signos vitales en 30 minutos."
            ),
        }


def cargar_dataset(data_path: Path) -> pd.DataFrame:
    """Carga el dataset local o lo descarga automáticamente desde UCI Machine Learning Repository."""
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        resp = requests.get(UCI_CLEVELAND_URL, timeout=30)
        resp.raise_for_status()
        data_path.write_text(resp.text, encoding="utf-8")

    df = pd.read_csv(
        data_path,
        header=None,
        names=COLUMNAS,
        na_values="?",
    )
    return df


def entrenar_y_guardar(base_dir: Path | None = None) -> dict:
    """Ejecuta las fases 2, 3 y 4 de CRISP-ML(Q) y guarda el modelo y sus métricas."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent
    data_path = root / "data" / "processed.cleveland.data"
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Fase 1 y 2: Carga y preparación
    df = cargar_dataset(data_path)
    total_filas = int(df.shape[0])
    total_columnas = int(df.shape[1])
    faltantes_por_col = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    total_faltantes = int(df.isna().sum().sum())

    # Binarización de la variable objetivo: 0 = sin riesgo/enfermedad, 1 = presencia (num > 0)
    df["target"] = (df["num"] > 0).astype(int)

    X = df[FEATURES].copy()
    y = df["target"].copy()

    # Control de calidad Fase 2: asegurar que la variable objetivo no esté en X
    assert "num" not in X.columns and "target" not in X.columns

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Pipeline de preprocesamiento sin fuga de datos
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    # Fase 3: Modelado (Modelo principal: Regresión Logística)
    modelo_lr = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    modelo_lr.fit(X_train, y_train)

    # Modelo de referencia para comparación (Random Forest)
    modelo_rf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=6,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    modelo_rf.fit(X_train, y_train)

    # Fase 4: Evaluación con datos de prueba no vistos en entrenamiento
    y_pred = modelo_lr.predict(X_test)
    y_proba = modelo_lr.predict_proba(X_test)[:, 1]

    y_pred_rf = modelo_rf.predict(X_test)
    y_proba_rf = modelo_rf.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_proba))
    cm = confusion_matrix(y_test, y_pred)

    rf_acc = float(accuracy_score(y_test, y_pred_rf))
    rf_rec = float(recall_score(y_test, y_pred_rf))
    rf_auc = float(roc_auc_score(y_test, y_proba_rf))

    # Gráfico de Matriz de Confusión
    fig, ax = plt.subplots(figsize=(6, 4.6), dpi=150)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Sin riesgo (0)", "Riesgo alto (1)"],
        yticklabels=["Sin riesgo (0)", "Riesgo alto (1)"],
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicción del modelo", color="#F8FAFC", fontsize=11, labelpad=10)
    ax.set_ylabel("Valor real (conjunto de prueba)", color="#F8FAFC", fontsize=11, labelpad=10)
    ax.set_title(
        "Matriz de Confusión - Regresión Logística (Test 20%)",
        color="#38BDF8",
        fontsize=12,
        weight="bold",
        pad=12,
    )
    ax.tick_params(colors="#E2E8F0")
    plt.tight_layout()
    cm_path = artifacts_dir / "matriz_confusion.png"
    fig.savefig(cm_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Verificación de los 3 casos precargados (Control de Calidad Fase 5)
    verificacion_casos = {}
    for key, info in CASOS_PRUEBA.items():
        df_caso = pd.DataFrame([info["valores"]], columns=FEATURES)
        prob = float(modelo_lr.predict_proba(df_caso)[0, 1])
        pred = int(modelo_lr.predict(df_caso)[0])
        rec_info = obtener_recomendacion(prob)
        verificacion_casos[key] = {
            "nombre": info["nombre"],
            "clase_predicha": pred,
            "probabilidad": round(prob * 100, 2),
            "nivel": rec_info["nivel"],
            "accion": rec_info["accion"],
        }

    # Guardado del modelo entrenado y métricas
    modelo_path = artifacts_dir / "modelo_triaje_lapaz.joblib"
    joblib.dump(modelo_lr, modelo_path)

    metricas = {
        "dataset": {
            "nombre": "Heart Disease (Cleveland) - UCI ML Repository",
            "url_uci": "https://archive.ics.uci.edu/dataset/45/heart+disease",
            "url_datos": UCI_CLEVELAND_URL,
            "filas": total_filas,
            "columnas_originales": total_columnas,
            "variables_entrada": len(FEATURES),
            "faltantes_detectados": total_faltantes,
            "faltantes_por_columna": faltantes_por_col,
            "distribucion_clases": {
                "sin_riesgo_0": int((y == 0).sum()),
                "riesgo_1": int((y == 1).sum()),
            },
            "filas_train": int(len(X_train)),
            "filas_test": int(len(X_test)),
        },
        "modelo": {
            "algoritmo": "Regresión Logística (LogisticRegression)",
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "parametros": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"},
        },
        "evaluacion": {
            "criterio_exito_accuracy": 0.80,
            "accuracy": round(acc, 4),
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "cumple_criterio": bool(acc >= 0.80),
            "matriz_confusion": cm.tolist(),
        },
        "comparacion_random_forest": {
            "accuracy": round(rf_acc, 4),
            "recall": round(rf_rec, 4),
            "roc_auc": round(rf_auc, 4),
        },
        "verificacion_casos": verificacion_casos,
    }

    metricas_path = artifacts_dir / "metricas.json"
    metricas_path.write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return metricas


if __name__ == "__main__":
    resultados = entrenar_y_guardar()
    print("=== ENTRENAMIENTO COMPLETADO CON ÉXITO ===")
    print(f"Accuracy (Prueba): {resultados['evaluacion']['accuracy']*100:.2f}%")
    print(f"Recall (Prueba):   {resultados['evaluacion']['recall']*100:.2f}%")
    print(f"F1-Score:          {resultados['evaluacion']['f1_score']*100:.2f}%")
    print(f"ROC-AUC:           {resultados['evaluacion']['roc_auc']*100:.2f}%")
    print("\n=== VERIFICACIÓN CASOS DE PRUEBA (CONTROL DE CALIDAD FASE 5) ===")
    for k, v in resultados["verificacion_casos"].items():
        print(f"- {v['nombre']}: {v['probabilidad']}% -> {v['nivel']}")
