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

# -------------------
# CONFIG / STOPWORDS
# -------------------
# Daftar stopword Bahasa Indonesia minimal (tambahan bisa kamu perluas)
INDO_STOPWORDS = {
    "yang","dan","di","ke","dari","pada","ini","itu","dengan","untuk","adalah",
    "atau","sebagai","sebuah","saja","harus","telah","karena","dalam","oleh",
    "kami","kamu","saya","dia","mereka","para","juga","lagi","tidak","ada",
    "itu","pada","pula","sehingga","agar","supaya","namun","tetapi","lebih",
    "sampai","sebagai","saat","ketika","baik","dari","ke","percuma","nya","kah",
    "lah","pun","amat","begitu","adalah","denganlah","adanya","antara","lebihnya"
}

# suffix list sederhana untuk rule-based stemming (opsional)
SUFFIXES = ["lah","kah","nya","ku","mu","i","kan","an"]

# -------------------
# TEXT PREPROCESSING
# -------------------
def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def simple_stem(word: str) -> str:
    """
    Very simple rule-based stemmer for Indonesian:
    iteratively strip common suffixes once.
    (Ini bukan pengganti Sastrawi tapi membantu sedikit.)
    """
    original = word
    changed = True
    # Batasi iterasi agar tidak merusak kata pendek
    iter_count = 0
    while changed and iter_count < 2:
        changed = False
        for suf in SUFFIXES:
            if len(word) - len(suf) >= 3 and word.endswith(suf):
                word = word[: -len(suf)]
                changed = True
                break
        iter_count += 1
    # safety: jika jadi kosong, kembalikan asli
    return word if word else original

def preprocess(text: str, do_stemming: bool = True) -> str:
    """
    Preprocessing pipeline:
    - case folding
    - remove punctuation & digits
    - tokenization via regex (alphabets only)
    - stopword removal (INDO_STOPWORDS)
    - optional simple stemming
    - normalize whitespace
    """
    if text is None:
        return ""

    # 1) lowercase
    text = text.lower()

    # 2) replace punctuation with space (keamanan), remove digits
    # keep Indonesian letters (a-z), but remove digits and punctuation
    text = re.sub(r"[\d]", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # 3) tokenization: ambil hanya kata alfabet (menghilangkan token dengan angka atau simbol)
    tokens = re.findall(r"\b[a-z]+\b", text)

    # 4) stopword removal
    tokens = [t for t in tokens if t not in INDO_STOPWORDS]

    # 5) optional simple stemming
    if do_stemming:
        tokens = [simple_stem(t) for t in tokens]

    # 6) normalize whitespace & return string
    return normalize_whitespace(" ".join(tokens))

# -------------------
# LOAD & INDEX DATA
# -------------------
def load_and_index(dataset_path="dataset", indexdir="indexdir", do_stemming=True):
    print("\n[INFO] Loading CSV files from:", dataset_path)
    all_docs = []
    filenames = [f for f in os.listdir(dataset_path) if f.endswith(".csv")]
    if not filenames:
        print("[ERROR] Tidak ditemukan file CSV di folder dataset/")
        return None

    for file in filenames:
        path = os.path.join(dataset_path, file)
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[WARN] Gagal baca {file}: {e}")
            continue
        # pastikan kolom judul & konten ada (case-insensitive)
        cols = {c.lower(): c for c in df.columns}
        if 'judul' not in cols or 'konten' not in cols:
            print(f"[WARN] File {file} tidak memiliki kolom 'judul' dan 'konten'. Lewati.")
            continue

        for _, row in df.iterrows():
            judul = str(row[cols['judul']]) if not pd.isna(row[cols['judul']]) else ""
            konten_raw = str(row[cols['konten']]) if not pd.isna(row[cols['konten']]) else ""
            konten_pp = preprocess(konten_raw, do_stemming=do_stemming)
            # skip jika kosong setelah preprocess
            if not konten_pp.strip():
                continue
            all_docs.append({
                "judul": judul,
                "konten_raw": konten_raw,
                "konten_pp": konten_pp
            })

    if not all_docs:
        print("[ERROR] Tidak ada dokumen valid untuk diindeks.")
        return None

    # whoosh index (store preprocessed content for searching if needed)
    if not os.path.exists(indexdir):
        os.makedirs(indexdir)
    schema = Schema(title=TEXT(stored=True), content=TEXT(stored=True), path=ID(stored=True))
    if not index.exists_in(indexdir):
        ix = index.create_in(indexdir, schema)
    else:
        ix = index.open_dir(indexdir)

    writer = ix.writer()
    for i, d in enumerate(all_docs):
        # simpan konten yang sudah dipreproses ke field content
        writer.add_document(title=d["judul"], content=d["konten_pp"], path=str(i))
    writer.commit()

    print(f"[INFO] Terindeks {len(all_docs)} dokumen ke '{indexdir}'.")

    # Build CountVectorizer and precompute doc vectors (untuk cepat saat query)
    vectorizer = CountVectorizer()
    contents_pp = [d["konten_pp"] for d in all_docs]
    doc_vectors = vectorizer.fit_transform(contents_pp)

    # Return necessary artifacts
    return {
        "whoosh_index": ix,
        "vectorizer": vectorizer,
        "doc_vectors": doc_vectors,
        "titles": [d["judul"] for d in all_docs],
        "raw_contents": [d["konten_raw"] for d in all_docs]
    }

# -------------------
# SEARCH
# -------------------
def search_query(artifacts):
    if artifacts is None:
        print("[ERROR] Dataset belum dimuat. Pilih menu [1] dulu.")
        return

    query_text = input("\nMasukkan query pencarian: ").strip()
    if not query_text:
        print("[INFO] Query kosong.")
        return

    # preprocess query sama seperti dokumen (penting agar vektor sesuai)
    query_pp = preprocess(query_text, do_stemming=True)

    # transform dan hitung cosine similarity
    q_vec = artifacts["vectorizer"].transform([query_pp])
    scores = cosine_similarity(q_vec, artifacts["doc_vectors"])[0]
    ranked_idx = scores.argsort()[::-1][:5]  # tetap 5 teratas sesuai instruksi

    print(f"\nHasil Pencarian untuk: \"{query_text}\"")
    print("====================================")
    for rank, idx in enumerate(ranked_idx, start=1):
        print(f"{rank}. Judul : {artifacts['titles'][idx]}")
        print(f"   Skor  : {scores[idx]:.4f}")
        # (opsional) tampilkan snippet dari raw content
        snippet = artifacts["raw_contents"][idx][:300].replace("\n", " ").strip()
        print(f"   Snippet: {snippet}...")
        print("------------------------------------")

# -------------------
# MAIN CLI
# -------------------
def main():
    artifacts = None
    while True:
        print("\n=== INFORMATION RETRIEVAL SYSTEM ===")
        print("[1] Load & Index Dataset")
        print("[2] Search Query")
        print("[3] Exit")
        print("====================================")
        choice = input("Pilih menu (1/2/3): ").strip()
        if choice == "1":
            # load dengan stemming sederhana; ubah do_stemming=False kalau mau non-stem
            artifacts = load_and_index(dataset_path="dataset", indexdir="indexdir", do_stemming=True)
        elif choice == "2":
            search_query(artifacts)
        elif choice == "3":
            print("Terima kasih! Keluar dari sistem...")
            break
        else:
            print("[ERROR] Pilihan tidak valid. Coba lagi.")

if __name__ == "__main__":
    main()
