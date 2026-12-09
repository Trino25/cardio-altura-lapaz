# CardioAltura LPZ — Proyecto Final TEMI (CRISP-ML(Q))

Aplicación web interactiva de apoyo a la toma de decisiones clínicas para el **triaje de riesgo cardiovascular en altura (La Paz - El Alto, Bolivia)**, desarrollada siguiendo las **6 fases de CRISP-ML(Q)** y sus controles de calidad ("Q").

---

## 1. Dataset y Algoritmo utilizados

- **Dataset público oficial:** Heart Disease (Cleveland) — UCI Machine Learning Repository (ID 45)
  - Página oficial: https://archive.ics.uci.edu/dataset/45/heart+disease
  - Descarga directa (usada automáticamente por el código): https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
  - Referencia en Kaggle: https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
- **Algoritmo principal:** Regresión Logística (`LogisticRegression` con `StandardScaler`, `OneHotEncoder`, `SimpleImputer` y `random_state=42`).

---

## 2. Cómo publicar el sitio web GRATIS en 3 minutos (para entregar el enlace)

### Paso 1: Edita los nombres de tu equipo
Abre el archivo `app.py` y edita la lista `INTEGRANTES` en las líneas 24–28.

### Paso 2: Sube esta carpeta a GitHub
1. Crea un repositorio nuevo (público) en https://github.com/new (por ejemplo: `cardio-altura-lapaz`).
2. Sube todos los archivos de esta carpeta (`app.py`, `train_model.py`, `requirements.txt`, `.streamlit/config.toml`, `README.md` y la carpeta `notebooks/`).

### Paso 3: Publica en Streamlit Community Cloud
1. Entra a https://share.streamlit.io e inicia sesión con tu cuenta de GitHub.
2. Haz clic en **"Create app"** -> **"Yup, I have an app"**.
3. Selecciona tu repositorio (`cardio-altura-lapaz`), rama `main` y archivo principal `app.py`.
4. Haz clic en **"Deploy!"**.
5. En 1 a 2 minutos, Streamlit descargará automáticamente el dataset oficial de UCI, entrenará el modelo, generará la matriz de confusión y te dará tu **enlace público** (ejemplo: `https://cardio-altura-lapaz.streamlit.app`). **Ese enlace es el entregable final.**

---

## 3. Cómo probarlo en tu laptop (Windows 11) antes de subirlo

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

---

## 4. Tips clave para la exposición (50 puntos)

1. **¿Por qué eligieron Heart Disease en lugar de crear datos ficticios?**
   Porque la metodología y la guía exigen un dataset público verificado (UCI ML Repository), y los factores cardiovasculares son críticos en La Paz (3.650 m) y El Alto (4.150 m) por la hipoxia en altura.
2. **¿Por qué Regresión Logística y no otro algoritmo?**
   Porque en datasets clínicos pequeños (303 registros) evita sobreajuste, supera el 80 % de exactitud con excelente Recall y entrega probabilidades bien calibradas para dividir el triaje en Bajo (<35 %), Moderado (35–70 %) y Alto (≥70 %).
3. **¿Por qué `cp = 4` (Asintomático) sale con riesgo alto?**
   En el dataset Cleveland de UCI, el código 4 representa pacientes sin angina típica clásica (isquemia silente), que históricamente concentran la mayor tasa de enfermedad coronaria confirmada.
4. **Demostración en vivo:** Haz clic en los botones **Caso 1**, **Caso 2** y **Caso 3** en la sección **5️⃣ Probar el modelo** y luego modifica un valor (por ejemplo, sube la presión arterial o marca angina por esfuerzo) para mostrar que el modelo responde en tiempo real.
