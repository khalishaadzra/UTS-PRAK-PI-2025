#!/usr/bin/env python3
# main.py
import os
import re
import string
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

# ----------------------------
# NLTK Setup (jalankan sekali)
# ----------------------------
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Stopword gabungan ID + EN
stop_words = set(stopwords.words('indonesian') + stopwords.words('english'))

# Inisialisasi stemmer Sastrawi
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Folder artefak untuk vectorizer & doc_vectors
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
    print("\n[INFO] Memuat dan mengindeks dataset...")

    all_docs = []
    for file in os.listdir(dataset_path):
        if file.endswith(".csv"):
            path = os.path.join(dataset_path, file)
            try:
                df = pd.read_csv(path)
            except Exception as e:
                print(f"[WARN] Gagal membaca {file}: {e}")
                continue

            if 'judul' not in df.columns or 'konten' not in df.columns:
                print(f"[SKIP] File {file} tidak memiliki kolom 'judul' dan 'konten'.")
                continue

            for _, row in df.iterrows():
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
    # Whoosh index
    # ----------------------------
    if not os.path.exists(INDEX_DIR):
        os.mkdir(INDEX_DIR)

    schema = Schema(title=TEXT(stored=True), content=TEXT(stored=True), source=TEXT(stored=True), path=ID(stored=True))
    if not index.exists_in(INDEX_DIR):
        ix = index.create_in(INDEX_DIR, schema)
    else:
        ix = index.open_dir(INDEX_DIR)

    writer = ix.writer()
    for i, doc in enumerate(all_docs):
        writer.add_document(title=doc["judul"], content=doc["konten"], source=doc["sumber"], path=str(i))
    writer.commit()

    # ----------------------------
    # Vectorizer & doc_vectors
    # ----------------------------
    vectorizer = CountVectorizer()
    contents = [d["konten"] for d in all_docs]
    doc_vectors = vectorizer.fit_transform(contents)

    # Simpan ke disk supaya bisa load ulang
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(DOCVECTORS_PATH, "wb") as f:
        pickle.dump(doc_vectors, f)

    print(f"[INFO] {len(all_docs)} dokumen berhasil diindeks dan disimpan.")
    return ix, [d["judul"] for d in all_docs], contents, [d["sumber"] for d in all_docs]

# ----------------------------
# LOAD ARTEFAK (VECTOR & DOC VECTORS)
# ----------------------------
def load_artifacts():
    try:
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer = pickle.load(f)
        with open(DOCVECTORS_PATH, "rb") as f:
            doc_vectors = pickle.load(f)
        if not index.exists_in(INDEX_DIR):
            print("[WARN] Whoosh index tidak ditemukan. Jalankan menu [1] dulu.")
            return None, None, None, None, None
        ix = index.open_dir(INDEX_DIR)
        return ix, vectorizer, doc_vectors
    except Exception as e:
        print(f"[WARN] Gagal load artefak: {e}")
        return None, None, None, None, None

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

    while True:
        print("\n=== INFORMATION RETRIEVAL SYSTEM ===")
        print("[1] Load & Index Dataset")
        print("[2] Search Query")
        print("[3] Exit")
        print("====================================")

        choice = input("Pilih menu (1/2/3): ")

        if choice == "1":
            ix, titles, contents, sources = load_and_index()
            if ix is not None:
                # juga simpan artefak vectorizer & doc_vectors sudah dilakukan di load_and_index
                vectorizer, doc_vectors = load_artifacts()[1:3]
        elif choice == "2":
            if vectorizer is None or doc_vectors is None:
                ix, vectorizer, doc_vectors = load_artifacts()[0:3]
            if ix is not None:
                search_query(ix, vectorizer, doc_vectors, titles, sources)
        elif choice == "3":
            print("Terima kasih! Keluar dari sistem...")
            break
        else:
            print("[ERROR] Pilihan tidak valid. Coba lagi.")

if __name__ == "__main__":
    main()
