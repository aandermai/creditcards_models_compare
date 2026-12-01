import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

RANDOM_STATE = 1834
DATA_PATH = "creditcard.csv"
TARGET = "Class"

# 1. Загрузка данных
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

# 2. Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)

# 3. Создание моделей и параметров
models = {
    "Bagging": (
        BaggingClassifier(
            estimator=DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        {
            "n_estimators": [20, 40, 60],
            "max_samples": [0.6, 0.8, 1.0],
            "max_features": [0.7, 1.0],
            "estimator__max_depth": [None, 8, 12],
            "estimator__min_samples_leaf": [1, 2, 4]
        }
    ),
    "Random Forest": (
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced_subsample"
        ),
        {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 8, 12, 16],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.7]
        }
    ),
    "LightGBM": (
        LGBMClassifier(
            objective="binary",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1
        ),
        {
            "n_estimators": [200, 400, 600],
            "learning_rate": [0.03, 0.05, 0.1],
            "num_leaves": [15, 31, 63],
            "max_depth": [-1, 8, 12],
            "min_child_samples": [20, 40, 80],
            "colsample_bytree": [0.8, 1.0],
            "class_weight": ["balanced"]
        }
    ),
    "CatBoost": (
        CatBoostClassifier(
            loss_function="Logloss",
            verbose=False,
            random_seed=RANDOM_STATE,
            thread_count=-1,
            allow_writing_files=False
        ),
        {
            "iterations": [400, 600, 800],
            "depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1],
            "l2_leaf_reg": [3, 5, 7, 9],
            "auto_class_weights": ["Balanced", "SqrtBalanced"],
            "random_strength": [0.5, 1, 2]
        }
    )

}

# 4. Настройка моделей и оценка результатов
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []
fitted_models = {}

for name, (model, params) in models.items():
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=8,
        scoring="f1_macro",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)
    test_f1 = f1_score(y_test, predictions, average="macro")

    results.append({
        "Model": name,
        "CV F1": search.best_score_,
        "Test F1": test_f1,
        "Best parameters": search.best_params_
    })

    fitted_models[name] = best_model

    print(f"\n{name}")
    print(f"CV macro F1: {search.best_score_:.5f}")
    print(f"Test macro F1: {test_f1:.5f}")
    print("Best parameters:", search.best_params_)

# 5. Сравнение моделей
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="Test F1", ascending=False)

print("\nИтоговое сравнение:")
print(results_df[["Model", "CV F1", "Test F1"]].to_string(index=False))


# 6. Матрица ошибок лучшей модели
best_name = results_df.iloc[0]["Model"]
best_model = fitted_models[best_name]
best_predictions = best_model.predict(X_test)

print(f"\nЛучшая модель: {best_name}")

print("\nОтчёт классификации:")
print(classification_report(
    y_test,
    best_predictions,
    target_names=["Legal", "Fraud"],
    digits=4
))

cm = confusion_matrix(y_test, best_predictions)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legal", "Fraud"]
).plot(cmap="Blues", values_format="d")

plt.title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
plt.show()
