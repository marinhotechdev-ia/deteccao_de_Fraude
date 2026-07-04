import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings('ignore')

# 1. EDA ESSENCIAL
df = pd.read_csv('retail_fraud_detection_100k.csv')

if 'fraud_flag' in df.columns:
    df.rename(columns={'fraud_flag': 'is_fraud'}, inplace=True)

print("--- EDA Essencial ---")
print("\nInfo:"); df.info()
print("\nDescribe:\n", df.describe())
print("\nValores Ausentes:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nProporção do Desbalanceamento da Classe Alvo ('is_fraud'):\n", df['is_fraud'].value_counts(normalize=True))

# Matriz de correlação
corr_matrix = df.corr(numeric_only=True)
print("\nMatriz de Correlação:\n", corr_matrix)

drop_cols = ['transaction_id', 'customer_id', 'transaction_timestamp']
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

# 2. PRÉ-PROCESSAMENTO
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
num_cols = X.select_dtypes(exclude=['object', 'category']).columns.tolist()

# Imputação pela mediana para evitar distorção por extremos. 
# RobustScaler para lidar com outliers comuns em dados de fraude.
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# Imputação pela moda (mais frequente). 
# OneHotEncoder para variáveis categóricas não ordinais.
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# Divisão com stratify=y para preservar proporção de fraudes no treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 3. TREINAMENTO SUPERVISIONADO & AVALIAÇÃO
results = []
trained_models = {}

def evaluate_model(name, y_true, y_pred, y_prob=None):
    results.append({
        'Modelo': name,
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    })

pipelines = {
    'Random Forest': Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced'))
    ]),
    'XGBoost': Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(random_state=42, n_jobs=-1, scale_pos_weight=(len(y)-sum(y))/sum(y) if sum(y) > 0 else 1, eval_metric='logloss'))
    ]),
    'LightGBM': Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LGBMClassifier(random_state=42, n_jobs=-1, is_unbalance=True, verbose=-1))
    ])
}

for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    evaluate_model(name, y_test, y_pred, y_prob)
    trained_models[name] = pipe

# 4. DETECÇÃO DE ANOMALIAS (ISOLATION FOREST)
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

isf = IsolationForest(random_state=42, n_jobs=-1, contamination=y_train.mean())
isf.fit(X_train_processed)

isf_preds = isf.predict(X_test_processed)
# Converter: -1 (anomalia) -> 1 (fraude), 1 (normal) -> 0 (legítima)
isf_preds_mapped = np.where(isf_preds == -1, 1, 0)
isf_scores = -isf.decision_function(X_test_processed)

evaluate_model('Isolation Forest', y_test, isf_preds_mapped, isf_scores)

# 5. AVALIAÇÃO COMPARATIVA E CONCLUSÃO
res_df = pd.DataFrame(results).sort_values(by='F1-Score', ascending=False)
print("\n--- Comparativo de Modelos ---")
print(res_df.to_markdown(index=False))

best_model_name = res_df.iloc[0]['Modelo']
print(f"\n--- Discussão / Conclusão ---")
print(f"O modelo mais adequado para este cenário foi o {best_model_name}, por apresentar o melhor F1-Score.")
print("Em detecção de fraude, dados são altamente desbalanceados, tornando F1-Score e ROC-AUC mais relevantes que acurácia.")
print(f"O modelo escolhido equilibrou eficientemente a identificação de fraudes reais (Recall) e a mitigação de falsos positivos (Precision).")

# Plot Matriz de Confusão do melhor modelo
if best_model_name in trained_models:
    best_preds = trained_models[best_model_name].predict(X_test)
else:
    best_preds = isf_preds_mapped

cm = confusion_matrix(y_test, best_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Legítima (0)', 'Fraude (1)'])
disp.plot(cmap='Blues')
plt.title(f'Matriz de Confusão - {best_model_name}')
plt.show()
