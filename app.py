"""
Sitio Web del Proyecto Final - Tecnologías Emergentes I
Metodología CRISP-ML(Q) aplicada a Triaje de Riesgo Cardiovascular en Altura (La Paz - El Alto)
"""

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from train_model import (
    CASOS_PRUEBA,
    FEATURES,
    entrenar_y_guardar,
    obtener_recomendacion,
)

# ==============================================================================
# CONFIGURACIÓN DEL EQUIPO (Edita aquí los nombres de tus compañeros)
# ==============================================================================
NOMBRE_PROYECTO = "CardioAltura LPZ: Sistema de Apoyo al Triaje Cardiovascular en Altura"
INTEGRANTES = [
    "Ricardo Ryan Trino Vasquez",
    "Jhon Santiago Challapa Callisaya",
    "Jhon Edgar Calle Machaca",
]
ASIGNATURA = "Tecnologías Emergentes I — Unidad 4: Fundamentos de Machine Learning"

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODELO_PATH = ARTIFACTS_DIR / "modelo_triaje_lapaz.joblib"
METRICAS_PATH = ARTIFACTS_DIR / "metricas.json"
CM_PATH = ARTIFACTS_DIR / "matriz_confusion.png"

st.set_page_config(
    page_title="CardioAltura LPZ | CRISP-ML(Q)",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS personalizados para dar acabado profesional
st.markdown(
    """
    <style>
    .qc-box {
        background-color: rgba(14, 165, 233, 0.12);
        border-left: 4px solid #0EA5E9;
        padding: 0.85rem 1rem;
        border-radius: 0.4rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 0.8rem;
        padding: 1.6rem;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 0.6rem;
        padding: 1rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Cargando y verificando modelo de Machine Learning...")
def cargar_recursos():
    if not MODELO_PATH.exists() or not METRICAS_PATH.exists() or not CM_PATH.exists():
        entrenar_y_guardar(ROOT)
    modelo = joblib.load(MODELO_PATH)
    metricas = json.loads(METRICAS_PATH.read_text(encoding="utf-8"))
    return modelo, metricas


def render_control_calidad(fase: str, texto: str):
    st.markdown(
        f"""
        <div class="qc-box">
            <strong>✅ Control de calidad (Q) — {fase}:</strong><br/>
            {texto}
        </div>
        """,
        unsafe_allow_html=True,
    )


modelo, metricas = cargar_recursos()

# Inicializar estado del formulario con el Caso 1 por defecto
if "form_values" not in st.session_state:
    st.session_state["form_values"] = dict(CASOS_PRUEBA["caso_1"]["valores"])
    st.session_state["caso_activo"] = CASOS_PRUEBA["caso_1"]["nombre"]
    st.session_state["caso_desc"] = CASOS_PRUEBA["caso_1"]["descripcion"]

# Barra lateral de navegación (estructura exacta de la guía CRISP-ML(Q))
st.sidebar.title("🫀 CardioAltura LPZ")
st.sidebar.caption("Metodología CRISP-ML(Q)")
seccion = st.sidebar.radio(
    "Navegación del proyecto",
    [
        "🏠 Inicio",
        "1️⃣ Problema y datos",
        "2️⃣ Preparación de los datos",
        "3️⃣ Modelo",
        "4️⃣ Evaluación",
        "5️⃣ Probar el modelo",
        "6️⃣ Monitoreo",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Contexto geográfico:**\nLa Paz (3.650 m) y El Alto (4.150 m)")
st.sidebar.markdown(
    "**Dataset oficial:**\n[UCI Heart Disease (ID 45)](https://archive.ics.uci.edu/dataset/45/heart+disease)"
)

# ==============================================================================
# SECCIÓN: INICIO
# ==============================================================================
if seccion == "🏠 Inicio":
    st.markdown(
        f"""
        <div class="hero-card">
            <h1 style="margin-bottom:0.3rem; color:#38BDF8;">{NOMBRE_PROYECTO}</h1>
            <p style="color:#CBD5E1; font-size:1.05rem; margin-bottom:0.8rem;">{ASIGNATURA}</p>
            <p style="font-size:1.15rem; color:#F8FAFC;">
                <strong>Necesidad que se resuelve:</strong> Apoyar al personal de enfermería y triaje en
                centros de primer nivel, terminales y estaciones de <strong>La Paz y El Alto</strong> para
                decidir qué pacientes o turistas recién llegados a la altura requieren oxígeno inmediato y
                derivación urgente a cardiología frente a quiénes solo necesitan reposo y observación.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.subheader("Integrantes del equipo")
        for integrante in INTEGRANTES:
            st.markdown(f"- **{integrante}**")

        st.subheader("Flujo CRISP-ML(Q) implementado")
        st.markdown(
            """
            1. **Comprensión del negocio y datos:** Definición del triaje en altura y exploración del dataset UCI Heart Disease.
            2. **Preparación de los datos:** Imputación sin fuga de datos, codificación One-Hot, escalado estándar y división 80/20 estratificada.
            3. **Modelado:** Entrenamiento de **Regresión Logística** con semilla fija (`random_state=42`).
            4. **Evaluación:** Validación en datos no vistos (Accuracy, Recall, F1, ROC-AUC y Matriz de Confusión).
            5. **Despliegue:** Sección interactiva *Probar el modelo* con 3 casos precargados y recomendación clínica accionable.
            6. **Monitoreo y mantenimiento:** Plan de vigilancia de deriva de datos, umbral de reentrenamiento y mitigación de riesgos éticos.
            """
        )

    with col2:
        st.subheader("Resumen rápido de resultados")
        ev = metricas["evaluacion"]
        ds = metricas["dataset"]
        m1, m2 = st.columns(2)
        m1.metric("Exactitud (Accuracy)", f"{ev['accuracy']*100:.1f}%", "Meta ≥ 80%")
        m2.metric("Sensibilidad (Recall)", f"{ev['recall']*100:.1f}%", "Casos de riesgo")
        m3, m4 = st.columns(2)
        m3.metric("ROC-AUC", f"{ev['roc_auc']*100:.1f}%")
        m4.metric("Registros analizados", f"{ds['filas']} pacientes")
        st.info(
            "👉 Usa el menú lateral izquierdo para recorrer las 6 fases de CRISP-ML(Q) o "
            "ir directamente a **5️⃣ Probar el modelo**."
        )

# ==============================================================================
# FASE 1: PROBLEMA Y DATOS
# ==============================================================================
elif seccion == "1️⃣ Problema y datos":
    st.title("Fase 1: Comprensión del negocio y de los datos")
    ds = metricas["dataset"]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Necesidad y decisión que se apoya")
        st.markdown(
            """
            En **La Paz (3.650 m s. n. m.)** y **El Alto (4.150 m s. n. m.)**, la hipoxia hipobárica
            incrementa la carga sobre el sistema cardiovascular en viajeros, turistas y pacientes con
            factores de riesgo ocultos.

            **Decisión operativa concreta:** Determinar, en el primer contacto de triaje (aeropuerto,
            estaciones de Mi Teleférico o centros de salud de primer nivel), **a qué paciente administrar
            oxígeno suplementario inmediato y derivar prioritariamente a un hospital de tercer nivel**
            (Hospital de Clínicas / Instituto Nacional de Tórax) frente a quién puede mantenerse en
            observación ambulatoria o reposo con hidratación.
            """
        )

    with col2:
        st.subheader("Criterio de éxito medible")
        st.success(
            """
            **Meta de desempeño:** Alcanzar una **exactitud (Accuracy) igual o superior al 80 %**
            en el conjunto de prueba, priorizando una **sensibilidad (Recall) alta** para minimizar
            los falsos negativos (evitar enviar a casa a un paciente con riesgo cardiovascular grave).
            """
        )
        st.markdown(
            f"""
            **Origen del conjunto de datos:**
            - **Repositorio:** UCI Machine Learning Repository — *Heart Disease (Cleveland)*
            - **Enlace oficial:** [archive.ics.uci.edu/dataset/45/heart+disease]({ds['url_uci']})
            - **Dimensiones:** **{ds['filas']} filas** y **{ds['columnas_originales']} columnas** (13 variables predictoras + 1 variable objetivo).
            - **Balance de clases (binarizado):** {ds['distribucion_clases']['sin_riesgo_0']} sin riesgo (0) · {ds['distribucion_clases']['riesgo_1']} con riesgo cardiovascular (1).
            """
        )

    st.subheader("Diccionario de variables del conjunto de datos")
    tabla_variables = pd.DataFrame(
        [
            ("age", "Numérica", "Edad del paciente en años."),
            ("sex", "Categórica (0/1)", "Sexo biológico (1 = Masculino, 0 = Femenino)."),
            ("cp", "Categórica (1–4)", "Tipo de dolor torácico (1: angina típica, 2: angina atípica, 3: no anginoso, 4: asintomático)."),
            ("trestbps", "Numérica", "Presión arterial sistólica en reposo al ingreso (mm Hg)."),
            ("chol", "Numérica", "Colesterol sérico en sangre (mg/dl)."),
            ("fbs", "Categórica (0/1)", "Glucemia en ayunas > 120 mg/dl (1 = Sí, 0 = No)."),
            ("restecg", "Categórica (0–2)", "Resultado del ECG en reposo (0: normal, 1: anomalía ST-T, 2: hipertrofia ventricular izq.)."),
            ("thalach", "Numérica", "Frecuencia cardíaca máxima alcanzada (latidos por minuto)."),
            ("exang", "Categórica (0/1)", "Angina inducida por ejercicio o esfuerzo físico (1 = Sí, 0 = No)."),
            ("oldpeak", "Numérica", "Depresión del segmento ST inducida por ejercicio respecto al reposo."),
            ("slope", "Categórica (1–3)", "Pendiente del segmento ST en esfuerzo máximo (1: ascendente, 2: plana, 3: descendente)."),
            ("ca", "Numérica (0–3)", "Número de vasos coronarios principales coloreados por fluoroscopia."),
            ("thal", "Categórica (3,6,7)", "Prueba de perfusión/talasemia (3: normal, 6: defecto fijo, 7: defecto reversible)."),
            ("num -> target", "Objetivo (0/1)", "Variable objetivo binarizada: 0 = sin enfermedad cardíaca, 1 = presencia de enfermedad (num > 0)."),
        ],
        columns=["Variable", "Tipo", "Significado clínico"],
    )
    st.dataframe(tabla_variables, use_container_width=True, hide_index=True)

    render_control_calidad(
        "Fase 1",
        "Se verificó que las 13 variables clínicas del dataset UCI Heart Disease (edad, presión arterial, "
        "frecuencia cardíaca, dolor torácico, ECG y antecedentes) contienen la información fisiológica "
        "necesaria para estimar riesgo cardiovascular y respaldar la decisión de derivación prioritaria.",
    )

# ==============================================================================
# FASE 2: PREPARACIÓN DE LOS DATOS
# ==============================================================================
elif seccion == "2️⃣ Preparación de los datos":
    st.title("Fase 2: Preparación de los datos")
    ds = metricas["dataset"]

    st.markdown(
        f"""
        Durante la inspección inicial se detectaron **{ds['faltantes_detectados']} valores faltantes**
        codificados con el símbolo `?` (distribuidos en `ca` y `thal`). Todas las transformaciones se
        encapsularon en un `ColumnTransformer` dentro de un `Pipeline` de `scikit-learn` para evitar
        cualquier fuga de datos (*data leakage*).
        """
    )

    tabla_prep = pd.DataFrame(
        [
            (
                "1. Binarización de la variable objetivo",
                "Se transformó `num` (0 a 4) en `target` binaria (0 = sin riesgo, 1 = riesgo) para alinearla con la decisión de triaje urgente.",
            ),
            (
                "2. División entrenamiento / prueba (80/20)",
                f"Se separaron {ds['filas_train']} registros para entrenamiento y {ds['filas_test']} para prueba con `stratify=y` y `random_state=42` para conservar la proporción de clases.",
            ),
            (
                "3. Imputación de datos faltantes",
                "Se imputaron nulos con mediana en numéricas (`SimpleImputer(strategy='median')`) y moda en categóricas (`most_frequent`), ajustados solo con el conjunto de entrenamiento.",
            ),
            (
                "4. Codificación de variables categóricas",
                "Se aplicó `OneHotEncoder(handle_unknown='ignore')` a `sex, cp, fbs, restecg, exang, slope, thal` para evitar relaciones de orden artificiales entre categorías.",
            ),
            (
                "5. Escalado de variables numéricas",
                "Se aplicó `StandardScaler()` a `age, trestbps, chol, thalach, oldpeak, ca` porque la Regresión Logística es sensible a las diferencias de magnitud entre variables.",
            ),
        ],
        columns=["Transformación aplicada", "Justificación"],
    )
    st.table(tabla_prep)

    render_control_calidad(
        "Fase 2",
        "Se verificó mediante aserciones en código que no quedan valores faltantes tras el pipeline de "
        "imputación, que las estadísticas de escalado se calculan exclusivamente sobre el 80 % de "
        "entrenamiento y que las columnas `num` y `target` nunca ingresan como variables predictoras.",
    )

# ==============================================================================
# FASE 3: MODELADO
# ==============================================================================
elif seccion == "3️⃣ Modelo":
    st.title("Fase 3: Modelado")
    mod = metricas["modelo"]
    rf = metricas["comparacion_random_forest"]
    ev = metricas["evaluacion"]

    st.subheader(f"Algoritmo elegido: {mod['algoritmo']}")
    st.markdown(
        """
        **¿Por qué se ajusta a este problema clínico?**
        - **Probabilidades bien calibradas:** No solo entrega un sí/no, sino una probabilidad continua
          (0 % a 100 %) que permite definir tres niveles claros de triaje en altura (**Bajo, Moderado y Alto**).
        - **Alto desempeño en conjuntos clínicos pequeños:** Con 303 pacientes, la Regresión Logística
          generaliza muy bien y evita el sobreajuste (*overfitting*) frecuente en árboles muy profundos.
        - **Interpretabilidad médica:** El personal de salud puede auditar fácilmente qué variables
          (presión arterial, angina por esfuerzo, depresión ST) aumentan el riesgo estimado.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Parámetros principales")
        st.json(
            {
                "algoritmo": "LogisticRegression",
                "C (regularización L2)": mod["parametros"]["C"],
                "solver": mod["parametros"]["solver"],
                "max_iter": mod["parametros"]["max_iter"],
                "random_state": mod["random_state"],
                "split_entrenamiento_prueba": f"{int((1-mod['test_size'])*100)}% / {int(mod['test_size']*100)}%",
            }
        )

    with col2:
        st.subheader("Comparación con modelo alternativo (Benchmark)")
        comp_df = pd.DataFrame(
            [
                ("Regresión Logística (Elegido)", f"{ev['accuracy']*100:.2f}%", f"{ev['recall']*100:.2f}%", f"{ev['roc_auc']*100:.2f}%"),
                ("Random Forest (Referencia)", f"{rf['accuracy']*100:.2f}%", f"{rf['recall']*100:.2f}%", f"{rf['roc_auc']*100:.2f}%"),
            ],
            columns=["Modelo", "Accuracy", "Recall", "ROC-AUC"],
        )
        st.table(comp_df)
        st.caption(
            "Ambos algoritmos se entrenaron con el mismo preprocesamiento y semilla (`random_state=42`). "
            "Se seleccionó Regresión Logística por su balance entre exactitud, sensibilidad y calibración de probabilidades."
        )

    render_control_calidad(
        "Fase 3",
        "Se fijó la semilla aleatoria `random_state=42` tanto en la partición de datos (`train_test_split`) "
        "como en el estimador (`LogisticRegression`), garantizando que cada reentrenamiento produzca "
        "exactamente los mismos coeficientes y predicciones.",
    )

# ==============================================================================
# FASE 4: EVALUACIÓN
# ==============================================================================
elif seccion == "4️⃣ Evaluación":
    st.title("Fase 4: Evaluación del modelo")
    ev = metricas["evaluacion"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy (Métrica principal)", f"{ev['accuracy']*100:.2f}%", "Meta ≥ 80%")
    c2.metric("Recall (Sensibilidad)", f"{ev['recall']*100:.2f}%")
    c3.metric("Precisión", f"{ev['precision']*100:.2f}%")
    c4.metric("ROC-AUC", f"{ev['roc_auc']*100:.2f}%")

    col_img, col_txt = st.columns([1.2, 1])
    with col_img:
        st.image(str(CM_PATH), caption="Matriz de confusión evaluada en el 20 % de prueba (61 pacientes).")

    with col_txt:
        st.subheader("Cumplimiento del criterio de éxito")
        if ev["cumple_criterio"]:
            st.success(
                f"✅ **Criterio cumplido:** El modelo obtuvo **{ev['accuracy']*100:.2f}% de Accuracy** "
                f"(superando la meta mínima del 80 %) y un **Recall de {ev['recall']*100:.2f}%** para "
                "identificar pacientes con riesgo cardiovascular."
            )
        else:
            st.warning(
                f"El modelo obtuvo {ev['accuracy']*100:.2f}% de Accuracy (por debajo de la meta del 80 %)."
            )

        cm = ev["matriz_confusion"]
        st.markdown(
            f"""
            **Lectura clínica de la matriz de confusión:**
            - **Verdaderos Negativos (VN = {cm[0][0]}):** Pacientes sanos identificados correctamente (evitan traslados innecesarios).
            - **Verdaderos Positivos (VP = {cm[1][1]}):** Pacientes con riesgo detectados oportunamente para derivación.
            - **Falsos Positivos (FP = {cm[0][1]}):** Pacientes evaluados por precaución adicional.
            - **Falsos Negativos (FN = {cm[1][0]}):** Casos de riesgo no detectados (métrica crítica a vigilar en monitoreo).
            """
        )

    render_control_calidad(
        "Fase 4",
        f"El modelo fue evaluado estrictamente con los {metricas['dataset']['filas_test']} pacientes "
        "reservados en el conjunto de prueba (20 %), los cuales nunca se utilizaron durante la imputación, "
        "el escalado ni el ajuste de parámetros del algoritmo.",
    )

# ==============================================================================
# FASE 5: PROBAR EL MODELO (SECCIÓN EXPERIMENTAL - 25 PUNTOS)
# ==============================================================================
elif seccion == "5️⃣ Probar el modelo":
    st.title("Fase 5: Despliegue — Probar el modelo")
    st.markdown(
        "Selecciona uno de los **3 casos de prueba precargados** para La Paz y El Alto, o modifica "
        "manualmente los parámetros clínicos del paciente para obtener la predicción y la recomendación de triaje."
    )

    # 1. Botones de casos de prueba precargados
    st.subheader("1. Casos de prueba precargados")
    b1, b2, b3 = st.columns(3)
    if b1.button("🚨 Caso 1: Turista en El Alto (Alto)", use_container_width=True):
        st.session_state["form_values"] = dict(CASOS_PRUEBA["caso_1"]["valores"])
        st.session_state["caso_activo"] = CASOS_PRUEBA["caso_1"]["nombre"]
        st.session_state["caso_desc"] = CASOS_PRUEBA["caso_1"]["descripcion"]
    if b2.button("⚠️ Caso 2: Viajero en Zona Sur (Moderado)", use_container_width=True):
        st.session_state["form_values"] = dict(CASOS_PRUEBA["caso_2"]["valores"])
        st.session_state["caso_activo"] = CASOS_PRUEBA["caso_2"]["nombre"]
        st.session_state["caso_desc"] = CASOS_PRUEBA["caso_2"]["descripcion"]
    if b3.button("✅ Caso 3: Joven en Sopocachi (Bajo)", use_container_width=True):
        st.session_state["form_values"] = dict(CASOS_PRUEBA["caso_3"]["valores"])
        st.session_state["caso_activo"] = CASOS_PRUEBA["caso_3"]["nombre"]
        st.session_state["caso_desc"] = CASOS_PRUEBA["caso_3"]["descripcion"]

    st.info(f"**Escenario seleccionado — {st.session_state['caso_activo']}:** {st.session_state['caso_desc']}")

    vals = st.session_state["form_values"]

    # Mapas amigables para dropdowns
    mapa_sexo = {1: "Masculino (1)", 0: "Femenino (0)"}
    mapa_cp = {
        1: "1 - Angina típica",
        2: "2 - Angina atípica",
        3: "3 - Dolor no anginoso",
        4: "4 - Asintomático (mayor asociación clínica)",
    }
    mapa_bin = {0: "No (0)", 1: "Sí (1)"}
    mapa_ecg = {
        0: "0 - Normal",
        1: "1 - Anomalía onda ST-T",
        2: "2 - Hipertrofia ventricular izquierda",
    }
    mapa_slope = {
        1: "1 - Ascendente",
        2: "2 - Plana",
        3: "3 - Descendente",
    }
    mapa_thal = {
        3.0: "3 - Normal",
        6.0: "6 - Defecto fijo",
        7.0: "7 - Defecto reversible",
    }

    col_form, col_res = st.columns([1.25, 1])

    with col_form:
        st.subheader("2. Datos clínicos del caso")
        with st.form("formulario_triaje"):
            f1, f2 = st.columns(2)
            age = f1.number_input("Edad (años)", min_value=18, max_value=95, value=int(vals["age"]))
            sex = f2.selectbox(
                "Sexo",
                options=[1, 0],
                index=[1, 0].index(int(vals["sex"])),
                format_func=lambda x: mapa_sexo[x],
            )

            cp = f1.selectbox(
                "Tipo de dolor torácico (cp)",
                options=[1, 2, 3, 4],
                index=[1, 2, 3, 4].index(int(vals["cp"])),
                format_func=lambda x: mapa_cp[x],
            )
            trestbps = f2.number_input(
                "Presión arterial en reposo (mm Hg)",
                min_value=80,
                max_value=220,
                value=int(vals["trestbps"]),
            )

            chol = f1.number_input(
                "Colesterol sérico (mg/dl)",
                min_value=100,
                max_value=600,
                value=int(vals["chol"]),
            )
            fbs = f2.selectbox(
                "Glucemia en ayunas > 120 mg/dl (fbs)",
                options=[0, 1],
                index=[0, 1].index(int(vals["fbs"])),
                format_func=lambda x: mapa_bin[x],
            )

            restecg = f1.selectbox(
                "Electrocardiograma en reposo (restecg)",
                options=[0, 1, 2],
                index=[0, 1, 2].index(int(vals["restecg"])),
                format_func=lambda x: mapa_ecg[x],
            )
            thalach = f2.number_input(
                "Frecuencia cardíaca máxima (lpm)",
                min_value=60,
                max_value=220,
                value=int(vals["thalach"]),
            )

            exang = f1.selectbox(
                "Angina inducida por esfuerzo (exang)",
                options=[0, 1],
                index=[0, 1].index(int(vals["exang"])),
                format_func=lambda x: mapa_bin[x],
            )
            oldpeak = f2.number_input(
                "Depresión del segmento ST (oldpeak)",
                min_value=0.0,
                max_value=6.5,
                step=0.1,
                value=float(vals["oldpeak"]),
            )

            slope = f1.selectbox(
                "Pendiente del segmento ST (slope)",
                options=[1, 2, 3],
                index=[1, 2, 3].index(int(vals["slope"])),
                format_func=lambda x: mapa_slope[x],
            )
            ca = f2.selectbox(
                "Vasos principales coloreados (ca)",
                options=[0.0, 1.0, 2.0, 3.0],
                index=[0.0, 1.0, 2.0, 3.0].index(float(vals["ca"])),
                format_func=lambda x: f"{int(x)} vasos",
            )

            thal = st.selectbox(
                "Perfusión miocárdica / Talasemia (thal)",
                options=[3.0, 6.0, 7.0],
                index=[3.0, 6.0, 7.0].index(float(vals["thal"])),
                format_func=lambda x: mapa_thal[x],
            )

            calcular = st.form_submit_button("🔬 Calcular riesgo y recomendación", use_container_width=True, type="primary")

    # Ejecutar predicción siempre con los valores actuales (o enviados)
    entrada_actual = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }
    if calcular:
        st.session_state["form_values"] = entrada_actual

    df_input = pd.DataFrame([entrada_actual], columns=FEATURES)
    probabilidad = float(modelo.predict_proba(df_input)[0, 1])
    clase_pred = int(modelo.predict(df_input)[0])
    rec = obtener_recomendacion(probabilidad)

    with col_res:
        st.subheader("3. Respuesta del modelo")
        st.metric(
            label="Probabilidad estimada de riesgo cardiovascular",
            value=f"{probabilidad * 100:.1f} %",
            delta=f"Clase predicha: {'Riesgo (1)' if clase_pred == 1 else 'Sin riesgo (0)'}",
        )
        st.progress(min(max(probabilidad, 0.0), 1.0))

        st.subheader("4. Recomendación operativa (La Paz - El Alto)")
        if rec["color"] == "error":
            st.error(f"**{rec['nivel']}**\n\n{rec['accion']}")
        elif rec["color"] == "warning":
            st.warning(f"**{rec['nivel']}**\n\n{rec['accion']}")
        else:
            st.success(f"**{rec['nivel']}**\n\n{rec['accion']}")

        st.caption(
            "Umbrales de decisión definidos para triaje en altura: "
            "< 35 % Riesgo Bajo · 35 %–69.9 % Riesgo Moderado · ≥ 70 % Riesgo Alto."
        )

    st.markdown("---")
    st.subheader("Resumen comparativo de los 3 casos de prueba")
    filas_verif = []
    for key, info in metricas["verificacion_casos"].items():
        filas_verif.append(
            {
                "Caso precargado": info["nombre"],
                "Probabilidad (Entrenamiento y Web)": f"{info['probabilidad']:.2f} %",
                "Nivel asignado": info["nivel"],
                "Acción recomendada": info["accion"],
            }
        )
    st.dataframe(pd.DataFrame(filas_verif), use_container_width=True, hide_index=True)

    render_control_calidad(
        "Fase 5",
        "Se verificó que los 3 casos de prueba precargados producen exactamente las mismas probabilidades "
        "y niveles de riesgo en el sitio web publicado que en el script de entrenamiento (`train_model.py` / Colab), "
        "ya que ambos cargan el mismo archivo serializado `modelo_triaje_lapaz.joblib`.",
    )

# ==============================================================================
# FASE 6: MONITOREO Y MANTENIMIENTO
# ==============================================================================
elif seccion == "6️⃣ Monitoreo":
    st.title("Fase 6: Monitoreo y mantenimiento")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("1. ¿Qué puede cambiar en los datos?")
        st.markdown(
            """
            - **Deriva poblacional (*Data Drift*):** El modelo actual fue entrenado con datos clínicos
              de Cleveland (EE. UU.). Al aplicarse en La Paz y El Alto, la población andina adaptada a
              la altura presenta valores basales distintos de hemoglobina, presión arterial y frecuencia
              cardíaca respecto a turistas extranjeros.
            - **Estacionalidad:** En invierno paceño (mayo–agosto) y temporadas altas de turismo
              aumentan las descompensaciones respiratorias y cardiovasculares.
            """
        )

    with c2:
        st.subheader("2. Señal para reentrenar el modelo")
        st.markdown(
            """
            - Se comparará mensualmente la predicción de triaje frente al diagnóstico médico final
              confirmado en el Hospital de Clínicas o centro de referencia.
            - **Umbral de reentrenamiento:** Si el **Recall cae por debajo del 78 %**, el **Accuracy
              baja del 80 %** durante una auditoría de 30 días, o se recolectan al menos **500 registros
              locales anonimizados** de pacientes atendidos en La Paz/El Alto, se ejecutará un nuevo
              ciclo CRISP-ML(Q).
            """
        )

    with c3:
        st.subheader("3. Riesgo ético y de mal uso")
        st.markdown(
            """
            - **Automatización sin supervisión médica:** El mayor riesgo es usar la web como diagnóstico
              definitivo en lugar de una herramienta de **apoyo al triaje**. Un falso negativo podría
              retrasar la atención de un infarto o edema agudo en altura.
            - **Mitigación:** Incluir siempre criterio médico humano, registrar consentimiento
              informado y proteger los datos clínicos bajo confidencialidad (sin almacenar nombres ni CI).
            """
        )

    render_control_calidad(
        "Fase 6",
        "Se definió el indicador principal a vigilar (Recall mensual y Accuracy frente a diagnósticos "
        "confirmados en hospitales de referencia) y el umbral objetivo (Recall < 78 % o Accuracy < 80 %) "
        "a partir del cual se dispara obligatoriamente el reentrenamiento del modelo.",
    )
