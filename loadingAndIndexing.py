import pandas as pd
import os
import csv 
import re 
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from tqdm import tqdm 
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from whoosh.index import create_in, open_dir
from whoosh.fields import Schema, TEXT, ID
import joblib 
import sys # Tambahkan ini

# --- FUNGSI DAN OBJEK GLOBAL UNTUK MULTIPROCESSING ---
Stemmer = StemmerFactory().create_stemmer()
stopword_remover = StopWordRemoverFactory().create_stop_word_remover()

def preprocess_text(text: str) -> list:
  text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
  text = Stemmer.stem(text)
  text = stopword_remover.remove(text)
  tokens = text.split()
  return tokens

# --- PENJAGA AGAR KODE TIDAK BERULANG SAAT MULTIPROCESSING ---
if __name__ == "__main__":

    file_names = [
        'dataset/etd_usk.csv',
        'dataset/etd_ugm.csv',
        'dataset/kompas.csv',
        'dataset/mojok.csv',
        'dataset/tempo.csv'
    ]

    all_dfs = []

    print("\nMemulai proses loading dan indexing dataset...")
    print("Memulai proses Load dan Standarisasi...")

    for file in file_names:
        try:
            # --- PERBAIKAN KRUSIAL DI SINI ---
            df = pd.read_csv(
                file,
                engine='python',        # Gunakan engine Python yang lebih fleksibel
                on_bad_lines='skip'     # Lewati baris yang benar-benar rusak
                # 'quoting=csv.QUOTE_NONE' TELAH DIHAPUS KARENA MERUSAK DATA
            )
            # -----------------------------------

            base_name = os.path.basename(file) 
            source_name = os.path.splitext(base_name)[0].replace('_', '-') 

            # Cek jika 'title' dan 'content' ada SETELAH dimuat
            if 'title' not in df.columns or 'content' not in df.columns:
                 print(f"PERINGATAN: File '{file}' tidak memiliki kolom 'title'/'content' SETELAH dimuat.")
                 print(f"Kolom yang ada: {df.columns.tolist()}")
                 print("File ini akan DILEWATI.")
                 continue

            print(f"File '{file}' dimuat. Sumber: {source_name}")
            df['source'] = source_name
            all_dfs.append(df)

        except FileNotFoundError:
            print(f"File '{file}' tidak ditemukan. Dilewati.")
        except Exception as e:
            print(f"Gagal memproses file '{file}' dengan error lain: {e}")

    if not all_dfs:
        print("\nGAGAL: Tidak ada file dataset yang berhasil dimuat. Program berhenti.")
        sys.exit(1)

    df_all = pd.concat(all_dfs, ignore_index=True)

    # --- BLOK DEBUG (TETAP SAYA SERTAKAN) ---
    print("\n" + "="*50)
    print("--- BLOK DEBUG: MEMERIKSA DATA YANG DIMUAT ---")
    print("Mencetak 5 baris pertama dari df_all[['title', 'content']]")
    try:
        pd.set_option('display.max_colwidth', 150)
        print(df_all[['title', 'content']].head(5))
    except KeyError:
        print("GAGAL DEBUG: Kolom 'title' atau 'content' tidak ditemukan.")
        print(f"Kolom yang ada adalah: {df_all.columns.tolist()}")
    print("="*50 + "\n")
    # --- AKHIR BLOK DEBUG ---

    print("\n--- Proses Selesai ---")
    print("Semua dataset berhasil digabungkan.")
    
    if 'title' not in df_all.columns or 'content' not in df_all.columns:
        print(f"\nGAGAL FATAL: Kolom 'title' tidak ditemukan di DataFrame gabungan.")
        print(f"Kolom yang ada: {df_all.columns.tolist()}")
        sys.exit(1)

    print("Menggabungkan title dan content...")
    df_all["text_for_ir"]=df_all["title"].fillna("") + " " + df_all["content"].fillna("")
    print('selesai')

    print("Memulai Preprocessing...")
    print("Function : preprocess_text dihasilkan")
    print("Menerapkan Preprocessing...")
    tqdm.pandas(desc="Memproses Corpus")
    df_all["tokens_bersih"] = df_all["text_for_ir"].progress_apply(preprocess_text)

    print("\nPreprocessing Selesai :)")
    print('\nMemulai indexing dan BoW...')
    df_all['clean_text_joined'] = df_all['tokens_bersih'].apply(lambda tokens: ' '.join(tokens))
    vectorizer = CountVectorizer()
    corpus_bow = vectorizer.fit_transform(df_all['clean_text_joined'])
    print('Matrix BoW Selesai dibuat...')

    print("\nHasil BoW:")
    print(f"Tipe data : {type(corpus_bow)}")
    print(f"Ukuran (Shape) matriks BoW: {corpus_bow.shape}")
    print(f"Terdapat: {corpus_bow.shape[0]} dokumen, {corpus_bow.shape[1]} kata unik")

    print("\nMenampilkan sample 10 kata pertama dari Matrix...")
    try:
        print(f"   - {vectorizer.get_feature_names_out()[1000:1010]}")
    except Exception as e:
        print(f"   - (Kosakata terlalu kecil untuk ditampilkan, error: {e})")
        print(f"   - {vectorizer.get_feature_names_out()[:10]}")

    print("\nMenyimpan model vectorizer...")
    joblib.dump(vectorizer, 'vectorizer.pkl')
    print('file "vectorizer.pkl" tersimpan')

    print("\nMenyimpan matrix BoW...")
    joblib.dump(corpus_bow, 'corpus_bow.pkl')
    print('file "corpus_bow.pkl" tersimpan')

    print("\nMenyimpan metadata (title dan source)...")
    df_all[['title', 'source']].to_pickle('df_metadata.pkl')
    print('file "df_metadata.pkl" tersimpan')

    print('Membuat direktori index...')
    schema = Schema(
        title=TEXT(stored=True),
        source=ID(stored=True),
        doc_id=ID(stored=True, unique=True),
        content=TEXT(stored=False)
    )

    index_dir = "indexdir"
    if not os.path.exists(index_dir):
        os.makedirs(index_dir)
        print(f"Direktori '{index_dir}' berhasil dibuat.")

    try:
      ix = create_in(index_dir, schema)
      print("Index berhasil dibuat.")
    except Exception as e:
      print(f"Gagal membuat index{e}")
      ix = open_dir(index_dir)
      print("Index berhasil dibuka.")

    print("Membersihkan nilai NaN (jika ada) dari kolom...")
    df_all['title'] = df_all['title'].fillna('')
    df_all['source'] = df_all['source'].fillna('')
    df_all['clean_text_joined'] = df_all['clean_text_joined'].fillna('')

    print("Memulai menambahkan dokumen ke index...")
    writer = ix.writer(procs=4, multisegment=True)

    for index, row in tqdm(df_all.iterrows(), total=df_all.shape[0], desc="Mengindeks Dokumen (Whoosh)"):
        try:
            writer.add_document(
                title=str(row['title']), 
                source=str(row['source']),
                doc_id=str(index), 
                content=str(row['clean_text_joined'])
            )
        except Exception as e:
            print(f"Gagal menambah dokumen di index {index}: {e}")

    print("\nMenyimpan commit...")
    writer.commit()
    print("\nIndexing Selesai")