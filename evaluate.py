from pathlib import Path

import joblib
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_absolute_error,r2_score,root_mean_squared_error)
from sklearn.model_selection import GridSearchCV, KFold,train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "processed" / "airfoil_clean.csv"
PREDICTIONS = ROOT / "dataset" / "processed" / "predictions.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODEL_DIR = ROOT / "models"
TARGET = "sound_pressure_db"
SEED = 42

SEARCHES = {
    "Random Forest": (RandomForestRegressor(random_state=SEED),{"n_estimators":[200, 400], "max_depth": [None,15],"min_samples_leaf": [1,2]}),
    "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),{"n_estimators":[200,500], "learning_rate":[0.05, 0.1],"max_depth":[3,4,5]}),
}

def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=150)
    plt.close()

def main():
    FIGURES.mkdir(parents=True,exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    X, y =df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fitted = {}
    for name, (model,grid) in SEARCHES.items():
        search = GridSearchCV(model, grid, cv=folds, n_jobs=-1, scoring="neg_root_mean_squared_error")
        fitted[name] = search.fit(X_train, y_train)
        print(f"{name}: CV RSME {-search.best_score_:.3f} dB, " f"{search.best_params_}")

    best_name = max(fitted, key=lambda n: fitted[n].best_score_)
    model = fitted[best_name].best_estimator_

    pred = model.predict(X_test)
    metrics = {"model": best_name,
               "test_r2": r2_score(y_test,pred),
               "test_rmse_db": root_mean_squared_error(y_test, pred),
               "test_mae_db": mean_absolute_error(y_test, pred)
    }
    pd.DataFrame([metrics]).round(3).to_csv(REPORTS / "metrics.csv", index=False)
    print("\n Table results: ", metrics)

    residual = y_test - pred
    plt.scatter(y_test, pred, s=10)
    limits = [y.min(), y.max()]
    plt.plot(limits, limits, "r--")
    plt.xlabel("Measure(dB)")
    plt.ylabel("Predicted (dB)")
    save("predicted_vs_measured.png")

    plt.scatter(pred, residual, s=10)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted (dB)")
    plt.ylabel("Measured - Predicted (dB)")
    save("residuals.png")

    results = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED)
    importance = pd.Series(results.importances_mean, index = X.columns).sort_values()
    importance.plot.barh()
    save("feature_importance.png")
    importance.rename("importance").to_csv(REPORTS / "feauture_importance.csv")

    out = X_test.assign(measured_db=y_test, predicted_db=pred, residual_db=residual)
    out.to_csv(PREDICTIONS, index=False)
    joblib.dump(model, MODEL_DIR / "best_model.joblib")
    print("Saved mdoel, predictions, metrics and charts.")

if __name__ == "__main__":
    main()
