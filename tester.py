import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler

# --data--
DS = pd.read_csv("jumlah_produksi_sampah.csv")
DH = pd.read_csv("Volume_Curah_Hujan,_Jumlah_Hari_Hujan,_dan_Curah_Hujan_Maksimum_di_Jawa_Barat_Tahun_2022.csv")
DB = pd.read_csv("bpbd-od_17600_jml_kejadian_bencana_banjir__kabupatenkota_v1_data.csv")

# --cleaning--
def normalize(x):
    return x.replace("KABUPATEN ", "").replace("KOTA ", "").strip()

for df in [DS, DH, DB]:
    df["kabupaten"] = df["nama_kabupaten_kota"].apply(normalize)

DS_agg = DS.groupby(["nama_provinsi", "kabupaten", "tahun"])["jumlah_produksi_sampah"].sum().reset_index()
DB_agg = DB.groupby(["nama_provinsi", "kabupaten", "tahun"])["jumlah_banjir"].sum().reset_index()
DH_agg = DH.groupby(["nama_provinsi", "kabupaten", "tahun"])["tinggi_hujan"].mean().reset_index()

# --merge--
mg = DS_agg.merge(DB_agg, on=["nama_provinsi", "kabupaten", "tahun"])
mg = mg.merge(DH_agg, on=["nama_provinsi", "kabupaten", "tahun"])

# --filter--
targets = ["BOGOR", "BANDUNG", "TASIKMALAYA"]
mg_filtered = mg[mg["kabupaten"].isin(targets)].copy()

# --morecleaning--
scaler = StandardScaler()
mg_filtered[['waste_std', 'rain_std']] = scaler.fit_transform(mg_filtered[['jumlah_produksi_sampah', 'tinggi_hujan']])

# --model statistic--
nb_model = smf.glm(
    "jumlah_banjir ~ waste_std + rain_std",
    data=mg_filtered,
    family=sm.families.NegativeBinomial()
).fit()

print(nb_model.summary())

#--visualize--
plt.figure(figsize=(7,5))
sns.regplot(
    data=mg,
    x="tinggi_hujan",
    y="jumlah_banjir",
    scatter_kws={"s":60},
    ci=95
)
plt.xlabel("Tinggi Hujan")
plt.ylabel("Jumlah Banjir")
plt.title("Hubungan Curah Hujan dan Jumlah Banjir")
plt.show()

plt.figure(figsize=(7,5))
sns.regplot(
    data=mg,
    x="jumlah_produksi_sampah",
    y="jumlah_banjir",
    scatter_kws={"s":60},
    ci=95,
    color="orange"
)
plt.xlabel("Jumlah Produksi Sampah")
plt.ylabel("Jumlah Banjir")
plt.title("Hubungan Sampah dan Jumlah Banjir")
plt.show()

plt.figure(figsize=(8,5))
sns.lineplot(
    data=mg,
    x="tahun",
    y="jumlah_banjir",
    hue="kabupaten",
    marker="o"
)
plt.xlabel("Tahun")
plt.ylabel("Jumlah Banjir")
plt.title("Tren Banjir Tahunan per Kota")
plt.show()

nb_model = smf.glm(
    "jumlah_banjir ~ jumlah_produksi_sampah + tinggi_hujan",
    data=mg,
    family=sm.families.NegativeBinomial()
).fit()

mg["pred_banjir"] = nb_model.predict(mg)

plt.figure(figsize=(6,6))
plt.scatter(mg["jumlah_banjir"], mg["pred_banjir"], s=60)
plt.plot([mg["jumlah_banjir"].min(), mg["jumlah_banjir"].max()],
         [mg["jumlah_banjir"].min(), mg["jumlah_banjir"].max()],
         linestyle="--")
plt.xlabel("Observed Floods")
plt.ylabel("Predicted Floods")
plt.title("Observed vs Predicted Flood Events")
plt.show()