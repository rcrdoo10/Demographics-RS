import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# ---------------- KONFIGURASI ----------------
K = 3

# Data testing (pengguna baru)
USER_BARU = {
    "Usia": 23,
    "Gender": "L",
    "Pekerjaan": "Karyawan",
    "Kota": "Yogyakarta",
}
# ---------------------------------------------

# 1. Baca dataset
df = pd.read_csv("DemographicsRS_DATASET.csv")
X = df[["Usia", "Gender", "Pekerjaan", "Kota"]]
y = df["Genre Favorit"]

print("=" * 70)
print("DEMOGRAPHIC RECOMMENDER SYSTEM (k-NN)")
print("=" * 70)
print(f"Pengguna baru : {USER_BARU}")
print(f"Nilai k       : {K}\n")

# 2. Normalisasi usia (manual, Min-Max) -> sama seperti 1 - selisih/rentang
usia_min = X["Usia"].min()
usia_max = X["Usia"].max()
rentang = usia_max - usia_min
print(f"Rentang usia  : {usia_max} - {usia_min} = {rentang}\n")

X_norm = X.copy()
X_norm["Usia"] = (X["Usia"] - usia_min) / rentang

uji = pd.DataFrame([USER_BARU])
uji["Usia"] = (uji["Usia"] - usia_min) / rentang

# 3. One-Hot Encoding (pandas)
#    data latih dan data uji digabung dulu supaya kolom dummy-nya sama
gabungan = pd.concat([X_norm, uji], ignore_index=True)
gabungan = pd.get_dummies(gabungan, columns=["Gender", "Pekerjaan", "Kota"], dtype=int)

X_latih = gabungan.iloc[:-1]      # 15 pengguna lama
X_uji = gabungan.iloc[[-1]]       # 1 pengguna baru

print("Hasil One-Hot Encoding (5 baris pertama):")
print(X_latih.head().to_string())
print()

# 4. Model k-NN (library)
model = KNeighborsClassifier(n_neighbors=K)
model.fit(X_latih, y)

# 5. Tetangga terdekat
jarak, indeks = model.kneighbors(X_uji)

print(f"TETANGGA TERDEKAT (k = {K})")
print("-" * 70)
for j, i in zip(jarak[0], indeks[0]):
    print(f"  {df.loc[i, 'Pengguna']:<8} jarak = {j:.3f}   genre = {df.loc[i, 'Genre Favorit']}")

# 6. Prediksi
prediksi = model.predict(X_uji)[0]
proba = model.predict_proba(X_uji)[0]

print("\nPROBABILITAS TIAP GENRE")
print("-" * 70)
for genre, p in sorted(zip(model.classes_, proba), key=lambda x: -x[1]):
    if p > 0:
        print(f"  {genre:<10} {p:.3f}")

print(f"\n>>> Genre yang direkomendasikan: {prediksi}")