import pandas as pd
import joblib
import re
import os
import sys
from whoosh.index import open_dir
from whoosh.qparser import QueryParser, OrGroup
from sklearn.metrics.pairwise import cosine_similarity
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

print("Memuat model dan indeks... Harap tunggu.")

INDEX_DIR = "indexdir"
VECTORIZER_PATH = 'vectorizer.pkl'
CORPUS_BOW_PATH = 'corpus_bow.pkl'
METADATA_PATH = 'df_metadata.pkl'

required_files = [VECTORIZER_PATH, CORPUS_BOW_PATH, METADATA_PATH]
if not os.path.exists(INDEX_DIR):
    print(f"Folder Indeks '{INDEX_DIR}' tidak ditemukan.")
    print("jalankan menu (1) dulu")
    sys.exit(1) 

for f in required_files:
    if not os.path.exists(f):
        print(f"KESALAHAN: File model '{f}' tidak ditemukan.")
        print("jalankan menu (1) dulu")
        sys.exit(1)

try:
    vectorizer = joblib.load(VECTORIZER_PATH)
    corpus_bow = joblib.load(CORPUS_BOW_PATH)
    df_metadata = pd.read_pickle(METADATA_PATH)

    ix = open_dir(INDEX_DIR)

except Exception as e:
    print(f"Terjadi error saat memuat model: {e}")
    sys.exit(1)

stemmer = StemmerFactory().create_stemmer()
stopword_remover = StopWordRemoverFactory().create_stop_word_remover()

def preprocess_text(text: str) -> str:
    
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    text = stemmer.stem(text)
    text = stopword_remover.remove(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Setup dataset selesai.")
print("Ketik 'e' atau 'q' untuk keluar.")

while True:
    print("-" * 50)

    raw_query = input("Masukkan query pencarian: ")

    if raw_query.lower() in ['e', 'q']:
        print("Menutup Sistem, Terima kasih telah menggunakan sistem pencarian ini")
        break

    if not raw_query.strip():
        print("Mohon isi query pencarian.")
        continue

    try:
        print(f"Memproses query: '{raw_query}'")
        clean_query = preprocess_text(raw_query)
        
        if not clean_query.strip():
            print("Tidak ada kata kunci yang valid setelah preprocessing.")
            continue
            
        print(f"Query bersih yang dihasilkan: '{clean_query}'")

        print("Retrieval (Whoosh), Mencari kandidat...")
        
        doc_ids_retrieved = []
        with ix.searcher() as searcher:
            
            parser = QueryParser("content", ix.schema, group=OrGroup)
            whoosh_query = parser.parse(clean_query)
            
            results = searcher.search(whoosh_query, limit=100) 
            
            doc_ids_retrieved = [int(r['doc_id']) for r in results]

        if not doc_ids_retrieved:
            print("\nTidak ada dokumen yang ditemukan.")
            continue

        print(f"Menemukan {len(doc_ids_retrieved)} dokumen kandidat.")

        print("Ranking (Cosine Similarity), Menghitung skor...")

        query_vec = vectorizer.transform([clean_query])
        candidate_vectors = corpus_bow[doc_ids_retrieved]
        scores = cosine_similarity(query_vec, candidate_vectors)[0] 
        scored_results = zip(doc_ids_retrieved, scores)
        sorted_results = sorted(scored_results, key=lambda x: x[1], reverse=True)

        print("\n" + "HASIL PENCARIAN (5 Teratas)")
        
        top_5_results = sorted_results[:5]

        for i, (doc_id, score) in enumerate(top_5_results):
            info = df_metadata.loc[doc_id]

            print(f"{i+1}. [Skor: {score:.4f}] {info['title']} (Sumber: {info['source']})")

    except Exception as e:
        print(f"\nTerjadi error saat memproses query: {e}")
        print("Silakan coba kueri lain.")