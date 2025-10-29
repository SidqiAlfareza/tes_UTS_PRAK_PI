import os
import subprocess
import sys

def check_index_exists():
    """Mengecek file-file load dan indexing dataset..."""
    required_files = [
        'vectorizer.pkl', 
        'corpus_bow.pkl', 
        'df_metadata.pkl'
    ]
    index_folder = 'indexdir'
    
    if not os.path.exists(index_folder):
        print("Direktori index 'indexdir' tidak ditemukan.")
        return False
    
    for f in required_files:
        if not os.path.exists(f):
            print(f"File '{f}' tidak ditemukan.")
            return False
            
    return True

def run_search_query():
    """Menjalankan skrip pencarian"""
    print("\n-~-Search Query-~-")
    try:
        subprocess.run([sys.executable, "search.py"], check=True)
        print("\nProses Pencarian Ditutup")
    except FileNotFoundError:
        print("\nKESALAHAN: File 'search.py' tidak ditemukan.")
    except Exception as e:
        print(f"\nTerjadi error saat pencarian: {e}")

def run_indexing_logic():

    if check_index_exists():
        print("\nINFO: Dataset telah di-load dan index sudah ada.")
        return True 

    print("\n Melakukan proses Load & Index Dataset ---")
    print("Index belum ditemukan. Memulai proses...")
    try:
        subprocess.run([sys.executable, "loadingAndIndexing.py"], check=True)
        print("\nIndexing berhasil")
        return True
    except FileNotFoundError:
        print("\nKESALAHAN: File 'loadingAndIndexing.py' tidak ditemukan.")
        return False
    except Exception as e:
        print(f"\nTerjadi error saat indexing: {e}")
        return False

def main_menu():
    index_ready = check_index_exists()

    while True:
        print("\n" + "=" * 30)
        print("  INFORMATION RETRIEVAL SYSTEM")
        print("=" * 30)
        print("[1] Load & Index Dataset")
        print("[2] Search Query")
        print("[3] Exit")
        print("=" * 30)
        
        if not index_ready:
            print("Index belum dibuat.")
            print("Jalankan menu (1) dulu.")
        else:
            print("Index Siap. Dapat langsung jalankan ke menu [2].")
            
        choice = input("Pilih menu (1/2/3): ")

        if choice == '1':
            index_ready = run_indexing_logic() 

            if index_ready:
                print("\nApakah Anda ingin langsung melakukan pencarian?")
                sub_choice = input("[Y] Ya \n[N] Tidak, kembali ke menu utama\nPilihan (Y/N): ").strip().lower()
                
                if sub_choice == 'y':
                    run_search_query()
                else:
                    print("Kembali ke menu utama...")
                    continue 
            
        elif choice == '2':
            if not index_ready:
                print("\nAnda tidak bisa melakukan pencarian.")
                print("Silakan jalankan Menu (1) dulu untuk membuat index.")
            else:
                run_search_query()
                
        elif choice == '3':
            print("Terima kasih, menutup program")
            break
            
        else:
            print("\nPilihan tidak valid. Silakan masukkan 1, 2, atau 3.")

# --- Jalankan program utama ---
if __name__ == "__main__":
    main_menu()