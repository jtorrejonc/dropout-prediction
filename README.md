# 🎓 Sistema de Alerta Temprana para la Deserción Académica (Early Dropout Prediction)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Context](https://img.shields.io/badge/Context-Higher%20Education%20Peru-red)

Este repositorio contiene el código fuente y la documentación del estudio **"Análisis de la deserción académica mediante modelos de aprendizaje supervisado"**. El proyecto desarrolla un sistema predictivo capaz de identificar estudiantes en riesgo de abandono durante las **primeras 3 semanas** del ciclo académico con una alta precisión, optimizado para el contexto universitario peruano.

## 📋 Tabla de Contenidos
- [Descripción del Proyecto](#-descripción-del-proyecto)
- [Resultados Clave](#-resultados-clave)
- [Metodología](#-metodología)
- [Stack Tecnológico](#-stack-tecnológico)
- [Instalación y Uso](#-instalación-y-uso)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Impacto de Negocio](#-impacto-de-negocio)
- [Autores y Referencias](#-autores-y-referencias)

## 📖 Descripción del Proyecto

La deserción universitaria en Perú alcanza tasas críticas . Los sistemas tradicionales detectan el riesgo tarde (semana 8 o final del ciclo), cuando la intervención es costosa y poco efectiva.

Este proyecto propone un **modelo de predicción ultra-temprana** que utiliza datos administrativos, demográficos y de asistencia de las primeras **3 semanas** para generar alertas preventivas.

**Objetivos:**
* Implementar y comparar 12 algoritmos de ML.
* Analizar 3 escenarios de muestreo (Original, SMOTE, Undersampling).
* Validar la incrementalidad de la predicción (Semana 3 vs. Semana 4 vs. Semana 8 + Parcial).

## 🚀 Resultados Clave

El modelo seleccionado como óptimo es **XGBoost** entrenado en el escenario original (desbalanceado), superando el estado del arte en detección temprana.

| Métrica | Semana 3 (Ultra-Temprana) | Semana 8 (Parcial) |
| :--- | :---: | :---: |
| **F1-Score** | **0.888** | **0.918** |
| **AUROC** | **0.987** | **0.990** |
| **Precision** | 0.863 | 0.882 |
| **Recall** | 0.915 | 0.957 |

> **Insight:** El modelo logra detectar el **91.5%** de los casos reales de deserción con solo 3 semanas de datos.

### Variables más Importantes (Feature Importance)
Las variables determinantes para la predicción en la semana 3 son:
1.  **Asistencia S3, S2, S1** (49.5% de importancia combinada).
2.  **Deuda Financiera**.
3.  **Modalidad** (Semipresencial presenta mayor riesgo).
4.  **Matrícula Atrasada**.

## 🛠 Metodología

El flujo de trabajo de ciencia de datos incluyó:

1.  **Preprocesamiento:**
    * Limpieza de datos y validación de integridad.
    * Ingeniería de características: Transformación de asistencia a variables ordinales, One-Hot Encoding de categóricas.
    * Escalado con `StandardScaler`.

2.  **Experimentación:**
    * **Algoritmos:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, MLP, AdaBoost, Extra Trees, KNN, LDA, XGBoost, LightGBM.
    * **Estrategias de Balanceo:** Original, SMOTE (Oversampling), Random Undersampling.

3.  **Optimización:**
    * Ajuste de hiperparámetros de XGBoost mediante `RandomizedSearchCV`.
    * Análisis de umbral de decisión (Threshold Tuning) priorizando F1-Score.

## 💻 Stack Tecnológico

El proyecto fue desarrollado en **Python 3.10** utilizando las siguientes librerías principales:

* **Procesamiento:** `pandas 2.0.3`, `numpy 1.24.3`
* **Modelado:** `scikit-learn 1.3.0`, `xgboost 2.0.3`, `lightgbm 4.1.0`
* **Balanceo:** `imbalanced-learn 0.11.0`

## ⚙️ Instalación y Uso

1.  **Clonar el repositorio:**
    ```bash
    git clone [https://github.com/tu-usuario/dropout-prediction.git](https://github.com/tu-usuario/dropout-prediction.git)
    cd dropout-prediction
    ```

2.  **Instalar dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Entrenar e inferir el modelo :**
    ```bash
    python src/train_inference.py
    ```

