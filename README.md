# Manhwa Translator 🐉

Penerjemah otomatis manhwa/webtoon **Korea → Indonesia / Inggris** berbasis web. Final Project mata kuliah *Computer Vision*.

**🔗 Live demo:** https://huggingface.co/spaces/dhaffa22ti/manhwa-translator

## Fitur
- 📚 Pustaka webtoon (grid cover → halaman detail → *reader* vertikal)
- 🔤 OCR teks Korea (*EasyOCR*) + terjemahan (*Google* via *deep-translator*), pilih bahasa ID/EN
- 🎈 **Deteksi balon pintar**: loloskan teks di dalam balon (termasuk balon gelap/berwarna) & buang *SFX* di luar balon
- ✏️ **Editor hasil terjemahan** langsung di reader: edit teks, geser/ubah ukuran kotak, ganti warna background (otomatis + manual), hapus, reset
- ⚡ Arsitektur **overlay**: gambar *raw* tampil instan, terjemahan jadi kotak HTML di atasnya
- 🛠️ Panel *Admin*: tambah judul, upload chapter, edit cover/deskripsi

## Tech stack
- **Backend:** *FastAPI* (Python)
- **CV/OCR:** *EasyOCR*, *OpenCV*, *Pillow*, *NumPy*
- **Terjemahan:** *deep-translator* (Google Translate)
- **Frontend:** HTML/CSS/JS custom (embedded), reader vertikal ala MangaDex/AsuraScans
- **Deploy:** *Docker* (Hugging Face Spaces)

## Cara kerja singkat
1. *EasyOCR* `readtext` mendeteksi + membaca teks Korea per halaman.
2. **Filter balon**: untuk tiap kotak teks, cek keseragaman warna *cincin tipis* di sekelilingnya → teks dalam balon lolos, *SFX* di atas artwork dibuang.
3. Baris dalam satu balon digabung, lalu diterjemahkan secara *batch*.
4. Hasil disajikan sebagai *overlay* HTML di atas gambar *raw* (bisa diedit pembaca), di-cache sebagai JSON.

## Menjalankan (Docker)
```bash
docker build -t manhwa-translator .
docker run -p 7860:7860 manhwa-translator
# buka http://localhost:7860
```
Data ditaruh di `data/<slug>/` (`info.json`, `cover.*`, dan folder chapter berisi gambar halaman).

## Limitasi (jujur)
- *SFX* yang kebetulan berada di atas bidang polos/gradien bisa lolos sebagai teks → bisa dihapus manual lewat editor.
- Akurasi OCR Korea tidak 100% (salah-baca karakter mungkin terjadi).
- OCR di CPU gratis ~8 detik/halaman (di-cache setelah proses pertama).

## Author
Dhaffa Maulana Shoufi (NIM 2255301041) — Teknik Informatika, Politeknik Caltex Riau.
