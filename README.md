# Test-Kamus-Ingris
Test Kamus Ingris
python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Dataset Kamus (Data Latih)
kamus = {
    "apple": "apel (buah berwarna merah atau hijau)",
    "application": "aplikasi (perangkat lunak komputer/HP)",
    "book": "buku (kumpulan kertas berisi tulisan)",
    "computer": "komputer (alat elektronik pengolah data)",
    "drink": "minum (memasukkan cairan ke dalam mulut)",
    "eat": "makan (memasukkan makanan ke dalam mulut)",
    "machine": "mesin (alat mekanik atau elektrik)",
    "school": "sekolah (tempat belajar mengajar)",
    "water": "air (cairan jernih tidak berasa)"
}

# Memisahkan kata kunci (Inggris) dan artinya (Indonesia)
kata_inggris = list(kamus.keys())
arti_indonesia = list(kamus.values())

# 2. Melatih Model dengan TF-IDF (analisis kemiripan karakter/huruf)
# analyzer='char_wb' memecah kata menjadi potongan huruf agar tahan terhadap typo
vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3))
tfidf_matrix = vectorizer.fit_transform(kata_inggris)

def cari_kata(input_user):
    # Ubah input user menjadi vektor angka
    input_vec = vectorizer.transform([input_user.lower()])
    
    # Hitung kemiripan antara input user dengan semua kata di kamus
    kemiripan = cosine_similarity(input_vec, tfidf_matrix).flatten()
    
    # Ambil indeks kata dengan nilai kemiripan tertinggi
    indeks_terbaik = kemiripan.argmax()
    skor_terbaik = kemiripan[indeks_terbaik]
    
    # Batas toleransi kemiripan (minimal 30% mirip)
    if skor_terbaik > 0.3:
        kata_ditemukan = kata_inggris[indeks_terbaik]
        arti = arti_indonesia[indeks_terbaik]
        return f"Hasil: '{kata_ditemukan}' -> {arti} (Akurasi kemiripan: {skor_terbaik:.0%})"
    else:
        return "Maaf, kata tidak ditemukan di dalam kamus."

# 3. Uji Coba Program
print("=== KAMUS PINTAR INGGRIS - INDONESIA ===")
print("Ketik 'keluar' untuk berhenti.\n")

while True:
    teks = input("Masukkan kata bahasa Inggris: ")
    if teks.lower() == 'keluar':
        break
    print(cari_kata(teks))
    print("-" * 40)
