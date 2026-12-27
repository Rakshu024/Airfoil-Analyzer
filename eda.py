import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sbn
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "processed" / "airfoil_clean.csv"
REPORT = ROOT / "reports"
FIGURES = REPORT / "figures"
TARGET = "sound_pressure_db"

def save(name: str) ->None:
    plt.tight_layout
    plt.savefig(FIGURES / name ,dpi=150)
    plt.close()

def plot_distributions(df: pd.DataFrame) ->None:
    df.hist(bins=30 , figsize=(12,7))
    save("distribution.png")

def plot_against_target(df: pd.DataFrame) ->None:
    feature = df.columns.drop(TARGET)
    fig,axes = plt.subplots(2,3,figsize=(14,8))
    for ax, col  in zip(axes.flat , feature):
        ax.scatter(df[col], df[TARGET] ,s=8 , alpha=0.4)
        ax.set_xlabel(col)
        ax.set_ylabel(TARGET)
        if col == "frequency_hz":
            ax.set_xscale("log")

    axes.flat[-1].axis("off")
    save("feature_vs_noise.png")

def correlation(df:pd.DataFrame) ->dict:
    results = {}
    for method in ("pearson","spearman"):
        corr = df.corr(method=method)
        results[method] = corr
        plt.figure(figsize=(9,7))
        sbn.heatmap(corr, annot=True ,fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
        save(f"{method}_correlation.png")
        print(f"\n{method.title()} corrrelation with noise:")
        print(corr[TARGET].drop(TARGET).sort_values().to_string())
    return results

def iqr_outliers(df: pd.DataFrame) ->pd.DataFrame:
    q1,q3 = df.quantile(0.25), df.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5*iqr , q3 + 1.5 * iqr
    count = ((df<low) | (df>high)).sum()
    table = pd.DataFrame({"lower_limit" : low, "upper_limit" : high ,"outlier":count, "percent":(count/len(df) *100).round(2)})
    print("\n IQR Outliers:\n" ,  table.to_string(), sep="")
    return table

def main() -> None:
    FIGURES.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(DATA)
    plot_distributions(df)
    plot_against_target(df)
    corr = correlation(df)
    outliers = iqr_outliers(df)
    summary = df.pivot_table(values=TARGET , index="velocity_ms",columns="chord_length_m",aggfunc="mean").round(2)

    with pd.ExcelWriter(REPORT / "eda_summary.xlsx") as writer:
        df.describe().T.to_excel(writer, sheet_name="statistics")
        corr["pearson"].to_excel(writer, sheet_name ="pearson")
        corr["spearman"].to_excel(writer,sheet_name="spearman")
        outliers.to_excel(writer,sheet_name="outliers")
        summary.to_excel(writer,sheet_name="noise_summary")
        df.to_excel(writer,sheet_name="data",index=False)
    print("\nSaved results to :",REPORT)

if __name__ == "__main__" :
    main()