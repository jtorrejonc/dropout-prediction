import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB


from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


try:
    import xgboost as xgb
    import lightgbm as lgb
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    LIBRERIAS_EXTERNAS = True
except ImportError as e:
    LIBRERIAS_EXTERNAS = False
    print(f"ADVERTENCIA: Falta instalar librería externa ({e.name}). Algunas funciones se desactivarán.")


archivo = 'Datos202502.csv' # Asegúrate que el archivo esté en la misma carpeta
df = pd.read_csv(archivo)

# Mapeo del Target (ABANDONO=1 para que sea la clase positiva)
df['ESTADO'] = df['ESTADO'].map({'ABANDONO': 1, 'ACTIVO': 0})

# Eliminación de columnas solicitadas
cols_drop = ['ESTADO']
X = df.drop(cols_drop, axis=1)
y = df['ESTADO']

# One-Hot Encoding
X = pd.get_dummies(X, drop_first=True)

# División Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Escalado (Fundamental para KNN, SVC, MLP, LR, LDA)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. DEFINICIÓN DE MODELOS
# -----------------------------------------------------------------------------
modelos = {
    # -- ANTERIORES --
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "SVC": SVC(probability=True, random_state=42),
    "MLP (Neuronal)": MLPClassifier(max_iter=1000, random_state=42),


    # -- NUEVOS PROPUESTOS --
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=100, random_state=42),
    "KNeighbors (KNN)": KNeighborsClassifier(n_neighbors=5), # Sensible a escala
    "LDA": LinearDiscriminantAnalysis()
}

# Añadir modelos externos si están instalados
if LIBRERIAS_EXTERNAS:
    modelos["XGBoost"] = xgb.XGBClassifier( eval_metric='logloss', random_state=42)
    modelos["LightGBM"] = lgb.LGBMClassifier(random_state=42, verbosity=-1)

# 3. ESTRATEGIAS DE BALANCEO
# -----------------------------------------------------------------------------
estrategias = {
    "1. Original": None
}

if LIBRERIAS_EXTERNAS:
    estrategias["2. SMOTE"] = SMOTE(random_state=42)
    estrategias["3. UnderSampling"] = RandomUnderSampler(random_state=42)
else:
    print("Saltando estrategias de balanceo (instala imbalanced-learn para activarlas).")

# 4. EJECUCIÓN
# -----------------------------------------------------------------------------
resultados = []

print(f"{'ESTRATEGIA':<18} | {'MODELO':<20} | {'ACC':<6} {'PREC':<6} {'RECALL':<6} {'F1':<6} {'AUC':<6}")
print("-" * 90)

for nombre_est, sampler in estrategias.items():

    # Aplicar balanceo (solo en train)
    if sampler:
        X_res, y_res = sampler.fit_resample(X_train_scaled, y_train)
    else:
        X_res, y_res = X_train_scaled, y_train

    for nombre_mod, modelo in modelos.items():
        # Selección de datos: Árboles vs Modelos de Distancia
        # Para simplificar el bucle con balanceo, usaremos datos escalados para TODOS.
        # (A los árboles no les afecta negativamente estar escalados).

        try:
            modelo.fit(X_res, y_res)
            y_pred = modelo.predict(X_test_scaled)

            # Probabilidades
            if hasattr(modelo, "predict_proba"):
                y_proba = modelo.predict_proba(X_test_scaled)[:, 1]
                roc = roc_auc_score(y_test, y_proba)
            else:
                roc = 0.0

            # Métricas
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            resultados.append({
                "Estrategia": nombre_est,
                "Modelo": nombre_mod,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1 Score": f1,
                "ROC AUC": roc
            })

            print(f"{nombre_est:<18} | {nombre_mod:<20} | {acc:.3f}  {prec:.3f}  {rec:.3f}  {f1:.3f}  {roc:.3f}")

        except Exception as e:
            print(f"Error en {nombre_mod}: {str(e)}")

print("-" * 90)