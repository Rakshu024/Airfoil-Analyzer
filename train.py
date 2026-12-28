from pathlib import Path 
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "processed" / "airfoil_clean.csv"
REPORTS = ROOT / "reports"
TARGET = "sound_pressure_db"
SEED = 42

MODELS = {
    "Baseline(mean)": DummyRegressor(strategy="mean"),
    "Linear Regression": make_pipeline(StandardScaler(),LinearRegression()),
    "Random Forest": RandomForestRegressor(n_estimators=2500,random_state=SEED),
    "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
}

def main() ->None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(DATA)
    X, y=df.drop(columns=TARGET), df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,y,test_size=0.2, random_state=SEED
    )
    print(f"Train rows: {len(X_train)}, test_rows: {len(X_test)}")

    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"r2":"r2",
               "rmse":"neg_root_mean_squared_error",
               "mae":"neg_mean_absolute_error"
            }
    rows=[]
    for name, model in MODELS.items():
        scores = cross_validate(model, X_train, y_train, cv=folds, scoring=scoring)
        rows.append({
            "model": name,
            "cv_r2": scores["test_r2"].mean(),
            "cv_rmse_db": -scores["test_rmse"].mean(),
            "cv_rmse_std": scores["test_rmse"].std(),
            "cv_mae_db": -scores["test_mae"].mean()
        })
    results = pd.DataFrame(rows).sort_values("cv_rmse_db").round(3)
    print("\n", results.to_string(index=False),sep="")
    results.to_csv(REPORTS / "model_comparison.csv", index=False)
    print("\n Saved", REPORTS / "model_comparison.csv")

if __name__ == "__main__":
    main()