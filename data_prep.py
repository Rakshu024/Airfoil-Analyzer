from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "dataset" / "raw" / "airfoil_self_noise.dat"
OUTPUT = ROOT / "dataset" /"processed"

columns = {
     "frequency_hz": "Frequency (Hz)",
    "angle_of_attack_deg": "Angle of attack (degrees)",
    "chord_length_m": "Chord length (m)",
    "velocity_ms": "Free-stream velocity (m/s)",
    "displacement_thickness_m": "Suction side displacement thickness (m)",
    "sound_pressure_db": "Scaled sound pressure level (dB), target",
}
def load() ->pd.DataFrame:
    return pd.read_csv(RAW,sep=r"\s+",header=None,names=list(columns))

def validate(df : pd.DataFrame) -> None:
    print("Shape = ",df.shape)
    print("Type = \n",df.dtypes)
    print("Missing values = " , df.isna().sum())
    print("Duplicated rows = " , df.duplicated().sum())
    print("Summary of the table = \n" , df.describe())
    positive = ["frequency_hz" , "chord_length_m" , "velocity_ms" , 
            "displacement_thickness_m" , "sound_pressure_db"]

    print("Non positive values = \n" , (df[positive] <= 0).sum())

def clean(df : pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    print("Rows removed : ", {before - len(df)})
    return df

def main() -> None:
    df = load();
    validate(df)
    clean(df).to_csv(OUTPUT / "airfoil_clean.csv", index=False)
    pd.DataFrame(columns.items(),columns = ["column","description"]).to_csv(OUTPUT / "data_dictionary.csv",index=False)
    print("Saved Files to",OUTPUT)

if __name__ == "__main__":
    main()
