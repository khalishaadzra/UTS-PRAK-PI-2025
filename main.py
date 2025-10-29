#!/usr/bin/env python3
# main.py
import os
import re
import string
import shutil
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from whoosh import index
from whoosh.fields import Schema, TEXT, ID
import pickle
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from tqdm import tqdm  

# ----------------------------
# NLTK Setup
# ----------------------------
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('indonesian') + stopwords.words('english'))
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Folder artefak
ARTIFACT_FOLDER = "artifacts"
if not os.path.exists(ARTIFACT_FOLDER):
    os.mkdir(ARTIFACT_FOLDER)

VECTORIZER_PATH = os.path.join(ARTIFACT_FOLDER, "vectorizer.pkl")
DOCVECTORS_PATH = os.path.join(ARTIFACT_FOLDER, "doc_vectors.pkl")
INDEX_DIR = "indexdir"

# ----------------------------
# TEXT PREPROCESSING
# ----------------------------
def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
    return " ".join(tokens)

# ----------------------------
# LOAD & INDEX DATASET
# ----------------------------
def load_and_index(dataset_path="dataset"):
    print("\n[INFO] Memuat dan mengindeks dataset baru...")

    # Hapus artefak lama agar tidak bentrok
    if os.path.exists(ARTIFACT_FOLDER):
        for f in os.listdir(ARTIFACT_FOLDER):
            os.remove(os.path.join(ARTIFACT_FOLDER, f))
    if os.path.exists(INDEX_DIR):
        shutil.rmtree(INDEX_DIR)

    all_docs = []
    dataset_files = [f for f in os.listdir(dataset_path) if f.endswith(".csv")]

    for file in tqdm(dataset_files, desc="[STEP 1/3] Membaca file dataset", unit="file"):
        path = os.path.join(dataset_path, file)
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[WARN] Gagal membaca {file}: {e}")
            continue

        if 'judul' not in df.columns or 'konten' not in df.columns:
            print(f"[SKIP] File {file} tidak memiliki kolom 'judul' dan 'konten'.")
            continue

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  └─ Memproses {file}", unit="dok"):
            if pd.isna(row['judul']) or pd.isna(row['konten']):
                continue
            clean_text = preprocess(str(row['konten']))
            all_docs.append({
                "judul": str(row['judul']),
                "konten": clean_text,
                "sumber": file.replace(".csv", "")
            })

    if not all_docs:
        print("[ERROR] Tidak ada dokumen valid ditemukan.")
        return None, None, None, None

    # ----------------------------
    # Buat Whoosh index baru
    # ----------------------------
    os.mkdir(INDEX_DIR)
    schema = Schema(title=TEXT(stored=True), content=TEXT(stored=True), source=TEXT(stored=True), path=ID(stored=True))
    ix = index.create_in(INDEX_DIR, schema)

    writer = ix.writer()
    for i, doc in tqdm(enumerate(all_docs), total=len(all_docs), desc="[STEP 2/3] Membuat indeks Whoosh", unit="dok"):
        writer.add_document(title=doc["judul"], content=doc["konten"], source=doc["sumber"], path=str(i))
    writer.commit()

    # ----------------------------
    # Simpan vectorizer & doc_vectors
    # ----------------------------
    print("\n[STEP 3/3] Membuat dan menyimpan vektor dokumen...")
    vectorizer = CountVectorizer()
    contents = [d["konten"] for d in all_docs]
    doc_vectors = vectorizer.fit_transform(contents)

    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(DOCVECTORS_PATH, "wb") as f:
        pickle.dump(doc_vectors, f)

    print(f"\n[INFO] {len(all_docs)} dokumen berhasil diindeks dan disimpan.")
    print("[STATUS] Sistem siap digunakan untuk pencarian.")
    return ix, [d["judul"] for d in all_docs], contents, [d["sumber"] for d in all_docs]

# ----------------------------
# LOAD ARTEFAK
# ----------------------------
def load_artifacts():
    try:
        if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(DOCVECTORS_PATH):
            print("[WARN] Artefak vectorizer belum tersedia.")
            return None, None, None
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer = pickle.load(f)
        with open(DOCVECTORS_PATH, "rb") as f:
            doc_vectors = pickle.load(f)
        ix = index.open_dir(INDEX_DIR)
        return ix, vectorizer, doc_vectors
    except Exception as e:
        print(f"[WARN] Gagal load artefak: {e}")
        return None, None, None

# ----------------------------
# SEARCH QUERY
# ----------------------------
def search_query(ix, vectorizer, doc_vectors, titles, sources):
    if ix is None or vectorizer is None or doc_vectors is None:
        print("[ERROR] Dataset belum dimuat. Pilih menu [1] dulu.")
        return

    query_text = input("\nMasukkan query pencarian: ")
    if not query_text.strip():
        print("[INFO] Query tidak boleh kosong.")
        return

    query_clean = preprocess(query_text)
    query_vector = vectorizer.transform([query_clean])
    scores = cosine_similarity(query_vector, doc_vectors)[0]
    ranked_indices = scores.argsort()[::-1][:5]

    print(f"\nHasil Pencarian untuk: \"{query_text}\"")
    print("====================================")
    for rank, idx in enumerate(ranked_indices, start=1):
        print(f"{rank}. Judul  : {titles[idx]}")
        print(f"   Sumber : {sources[idx]}")
        print(f"   Skor   : {scores[idx]:.4f}")
        print("------------------------------------")

# ----------------------------
# MAIN CLI
# ----------------------------
def main():
    ix = None
    vectorizer = None
    doc_vectors = None
    titles = None
    sources = None
    dataset_loaded = False

    while True:
        print("\n=== INFORMATION RETRIEVAL SYSTEM ===")
        print("[1] Load & Index Dataset (refresh data baru)")
        print("[2] Search Query")
        print("[3] Exit")
        print("====================================")

        choice = input("Pilih menu (1/2/3): ")

        if choice == "1":
            ix, titles, contents, sources = load_and_index()
            ix, vectorizer, doc_vectors = load_artifacts()
            dataset_loaded = True

        elif choice == "2":
            if not dataset_loaded:
                print("[INFO] Memuat artefak terakhir...")
                ix, vectorizer, doc_vectors = load_artifacts()
                if ix is None:
                    print("[ERROR] Tidak ada data yang bisa digunakan. Jalankan menu [1] dulu.")
                    continue
                # Load judul & sumber dari index
                titles = [f"Dokumen {i}" for i in range(doc_vectors.shape[0])]
                sources = ["(sumber tidak diketahui)"] * doc_vectors.shape[0]
                dataset_loaded = True

            search_query(ix, vectorizer, doc_vectors, titles, sources)

        elif choice == "3":
            print("Terima kasih! Keluar dari sistem...")
            break
        else:
            print("[ERROR] Pilihan tidak valid. Coba lagi.")

if __name__ == "__main__":
    main()
