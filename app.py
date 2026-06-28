import os, re, json, glob, shutil, zipfile, io
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from deep_translator import GoogleTranslator
import easyocr

from fastapi import FastAPI, Form, File, UploadFile
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse

# ====== Konfigurasi ======
DIR_DATA = os.environ.get("DIR_DATA", "data")
DIR_CACHE = os.environ.get("DIR_CACHE", "cache")
os.makedirs(DIR_DATA, exist_ok=True)
os.makedirs(DIR_CACHE, exist_ok=True)

AMBANG_KEYAKINAN = 0.10
PAKAI_FILTER_BALON = True
MARGIN_BALON = 8
TOL_BALON = 35
AMBANG_BALON = 0.7
EKSTENSI_GAMBAR = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

_reader = None
def get_reader():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(['ko', 'en'], gpu=False)
    return _reader


# ====== OCR -> filter balon ======
def cari_font(ukuran):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]:
        try:
            return ImageFont.truetype(p, ukuran)
        except Exception:
            continue
    return ImageFont.load_default()


def bungkus_teks(draw, teks, font, lebar_maks):
    baris, sekarang = [], ""
    for k in teks.split():
        coba = (sekarang + " " + k).strip()
        if draw.textlength(coba, font=font) <= lebar_maks or not sekarang:
            sekarang = coba
        else:
            baris.append(sekarang)
            sekarang = k
    if sekarang:
        baris.append(sekarang)
    return baris


def tulis_di_kotak(img_pil, teks, x0, y0, x1, y1):
    draw = ImageDraw.Draw(img_pil)
    lebar = max(10, x1 - x0)
    tinggi = max(10, y1 - y0)
    font = cari_font(10)
    baris = [teks]
    tinggi_baris = 14
    for ukuran in range(28, 7, -1):
        font = cari_font(ukuran)
        baris = bungkus_teks(draw, teks, font, lebar - 6)
        tinggi_baris = ukuran + 4
        if tinggi_baris * len(baris) <= tinggi - 4:
            break
    y = y0 + (tinggi - tinggi_baris * len(baris)) // 2
    for b in baris:
        w = draw.textlength(b, font=font)
        draw.text((x0 + (lebar - w) // 2, y), b, fill=(0, 0, 0), font=font)
        y += tinggi_baris


def kotak_dari_titik(kotak):
    t = np.array(kotak).astype(int)
    return int(t[:, 0].min()), int(t[:, 1].min()), int(t[:, 0].max()), int(t[:, 1].max())


def di_dalam_balon(img, kotak):
    """Cek apakah kotak teks ada di dalam balon: cincin tipis di sekeliling teks
    harus seragam warnanya (ciri fill balon), bukan ramai (ciri art/SFX).
    Tahan balon gelap/warna karena pakai keseragaman, bukan kecerahan."""
    x0, y0, x1, y1 = kotak_dari_titik(kotak)
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return False
    ex0, ey0 = max(0, x0 - MARGIN_BALON), max(0, y0 - MARGIN_BALON)
    ex1, ey1 = min(w, x1 + MARGIN_BALON), min(h, y1 + MARGIN_BALON)
    sub = img[ey0:ey1, ex0:ex1].astype(np.int32)
    m = np.ones(sub.shape[:2], bool)
    m[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0] = False
    ring = sub[m]
    if ring.shape[0] < 10:
        return True
    med = np.median(ring, axis=0)
    near = float((np.abs(ring - med).max(axis=1) <= TOL_BALON).mean())
    return near >= AMBANG_BALON


def warna_kotak(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return [255, 255, 255]
    pot = img[y0:y1, x0:x1].reshape(-1, 3)
    bg = np.median(pot, axis=0)
    return [int(bg[0]), int(bg[1]), int(bg[2])]


def gabung_kotak_berdekatan(deteksi):
    kl = []
    for kotak, teks, conf in deteksi:
        x0, y0, x1, y1 = kotak_dari_titik(kotak)
        kl.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "teks": teks, "conf": conf})
    kl.sort(key=lambda b: (b["y0"], b["x0"]))
    gab = []
    for b in kl:
        ket = False
        for g in gab:
            tb = max(1, b["y1"] - b["y0"])
            ox = min(b["x1"], g["x1"]) - max(b["x0"], g["x0"])
            lm = max(1, min(b["x1"] - b["x0"], g["x1"] - g["x0"]))
            jy = b["y0"] - g["y1"]
            if ox > 0.2 * lm and -tb <= jy <= 1.1 * tb:
                g["x0"] = min(g["x0"], b["x0"])
                g["y0"] = min(g["y0"], b["y0"])
                g["x1"] = max(g["x1"], b["x1"])
                g["y1"] = max(g["y1"], b["y1"])
                g["teks"] = (g["teks"] + " " + b["teks"]).strip()
                g["conf"] = min(g["conf"], b["conf"])
                ket = True
                break
        if not ket:
            gab.append(dict(b))
    return gab


def terjemah_batch(teks_list, bahasa):
    if not teks_list:
        return []
    tr = GoogleTranslator(source='ko', target=bahasa)
    try:
        hasil = tr.translate_batch(teks_list)
        return [(h or o) for h, o in zip(hasil, teks_list)]
    except Exception:
        out = []
        for t in teks_list:
            try:
                out.append(tr.translate(t) or t)
            except Exception:
                out.append(t)
        return out


def analisa_gambar(gambar, bahasa_tujuan):
    """OCR + filter balon + terjemah. Balikin (w, h, [box]) koordinat pixel."""
    img = np.array(gambar.convert("RGB"))
    h, w = img.shape[:2]
    hasil = get_reader().readtext(img)
    lolos = []
    for kotak, teks, conf in hasil:
        teks = teks.strip()
        if conf < AMBANG_KEYAKINAN or not teks:
            continue
        if PAKAI_FILTER_BALON and not di_dalam_balon(img, kotak):
            continue
        lolos.append((kotak, teks, conf))
    gabungan = gabung_kotak_berdekatan(lolos)
    teks_list = [g["teks"].strip() for g in gabungan]
    arti_list = terjemah_batch(teks_list, bahasa_tujuan)
    boxes = []
    for g, arti in zip(gabungan, arti_list):
        if not g["teks"].strip():
            continue
        boxes.append({"x0": g["x0"], "y0": g["y0"], "x1": g["x1"], "y1": g["y1"],
                      "ko": g["teks"].strip(), "tr": arti,
                      "bg": warna_kotak(img, g["x0"], g["y0"], g["x1"], g["y1"])})
    return w, h, boxes


def terjemahkan_gambar(gambar, bahasa_tujuan):
    """Versi 'bake' (cetak ke pixel) -- dipakai endpoint /api/page lama."""
    keluar = gambar.convert("RGB").copy()
    draw = ImageDraw.Draw(keluar)
    _, _, boxes = analisa_gambar(gambar, bahasa_tujuan)
    for b in boxes:
        draw.rectangle([b["x0"], b["y0"], b["x1"], b["y1"]], fill=(255, 255, 255))
        tulis_di_kotak(keluar, b["tr"], b["x0"], b["y0"], b["x1"], b["y1"])
    return keluar


# ====== Perpustakaan ======
def urut_alami(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]


def slugify(nama):
    s = re.sub(r'[^a-zA-Z0-9]+', '-', (nama or "").strip().lower()).strip('-')
    return s or "manhwa"


def terjemah_judul(teks):
    teks = (teks or "").strip()
    if not teks:
        return teks
    try:
        hasil = GoogleTranslator(source='auto', target='en').translate(teks)
        return (hasil or teks).strip()
    except Exception:
        return teks


def daftar_manhwa():
    if not os.path.isdir(DIR_DATA):
        return []
    return sorted([d for d in os.listdir(DIR_DATA)
                   if os.path.isdir(os.path.join(DIR_DATA, d))], key=urut_alami)


def _baca_info_json(folder):
    p = os.path.join(folder, "info.json")
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _tulis_info_json(folder, d):
    try:
        os.makedirs(folder, exist_ok=True)
        json.dump(d, open(os.path.join(folder, "info.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    except Exception:
        pass


def info_manhwa(slug):
    folder = os.path.join(DIR_DATA, slug)
    d = _baca_info_json(folder)
    title_ko = d.get("title_ko") or d.get("title") or slug
    title_en = d.get("title_en")
    perlu_simpan = False
    if not title_en:
        title_en = terjemah_judul(title_ko)
        d["title_ko"] = title_ko
        d["title_en"] = title_en
        perlu_simpan = True
    description = d.get("description", "")
    cover_path = None
    if d.get("cover"):
        cp = os.path.join(folder, d["cover"])
        if os.path.exists(cp):
            cover_path = cp
    if not cover_path:
        for c in sorted(glob.glob(os.path.join(folder, "cover.*"))):
            cover_path = c
            break
    if perlu_simpan:
        _tulis_info_json(folder, d)
    beda = title_en and title_en.strip().lower() != title_ko.strip().lower()
    display = f"{title_en} ({title_ko})" if beda else title_ko
    return {"title_ko": title_ko, "title_en": title_en or title_ko,
            "title_display": display, "description": description, "cover_path": cover_path}


def daftar_chapter(slug):
    folder = os.path.join(DIR_DATA, slug)
    paths = []
    for pola in ["*.cbz", "*.zip", "chapters/*.cbz", "chapters/*.zip"]:
        paths += glob.glob(os.path.join(folder, pola))
    paths.sort(key=lambda p: urut_alami(os.path.basename(p)))
    return paths


def nama_chapter(path):
    return os.path.splitext(os.path.basename(path))[0]


def ekstrak_halaman(slug, cbz_path):
    stem = nama_chapter(cbz_path)
    out_dir = os.path.join(DIR_CACHE, slug, stem, "_raw")
    if os.path.isdir(out_dir):
        ada = sorted(glob.glob(os.path.join(out_dir, "*")), key=urut_alami)
        if ada:
            return ada
    os.makedirs(out_dir, exist_ok=True)
    pages = []
    try:
        with zipfile.ZipFile(cbz_path) as z:
            nama = [n for n in z.namelist()
                    if (not n.endswith('/')) and n.lower().endswith(EKSTENSI_GAMBAR)]
            nama.sort(key=urut_alami)
            for i, n in enumerate(nama):
                ext = os.path.splitext(n)[1].lower() or ".png"
                p = os.path.join(out_dir, f"{i:04d}{ext}")
                with open(p, "wb") as f:
                    f.write(z.read(n))
                pages.append(p)
    except Exception:
        return []
    return pages


def _placeholder_file():
    p = os.path.join(DIR_CACHE, "_placeholder.png")
    if not os.path.exists(p):
        Image.new("RGB", (300, 400), (35, 35, 40)).save(p)
    return p


def cover_file(slug):
    info = info_manhwa(slug)
    if info["cover_path"] and os.path.exists(info["cover_path"]):
        return info["cover_path"]
    chs = daftar_chapter(slug)
    if chs:
        pages = ekstrak_halaman(slug, chs[0])
        if pages:
            return pages[0]
    return _placeholder_file()


def cover_url(slug):
    try:
        v = int(os.path.getmtime(cover_file(slug)))
    except Exception:
        v = 0
    return f"/api/cover/{slug}?v={v}"


def raw_file(slug, ch, idx):
    chs = daftar_chapter(slug)
    if ch < 0 or ch >= len(chs):
        return None
    pages = ekstrak_halaman(slug, chs[ch])
    if idx < 0 or idx >= len(pages):
        return None
    return pages[idx]


def halaman_file(slug, ch, idx, bahasa, raw):
    p = raw_file(slug, ch, idx)
    if not p:
        return None
    if raw:
        return p
    chs = daftar_chapter(slug)
    cache = os.path.join(DIR_CACHE, slug, nama_chapter(chs[ch]), f"{idx:04d}_{bahasa}.png")
    if os.path.exists(cache):
        return cache
    try:
        out = terjemahkan_gambar(Image.open(p).convert("RGB"), bahasa)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        out.save(cache)
        return cache
    except Exception:
        return p


def data_halaman(slug, ch, idx, bahasa):
    """Balikin JSON deteksi+terjemahan (koordinat fraksi 0-1) buat overlay. Di-cache."""
    p = raw_file(slug, ch, idx)
    if not p:
        return None
    chs = daftar_chapter(slug)
    cache = os.path.join(DIR_CACHE, slug, nama_chapter(chs[ch]), f"{idx:04d}_{bahasa}.json")
    if os.path.exists(cache):
        try:
            return json.load(open(cache, encoding="utf-8"))
        except Exception:
            pass
    try:
        w, h, boxes = analisa_gambar(Image.open(p).convert("RGB"), bahasa)
        fb = [{"x": b["x0"] / w, "y": b["y0"] / h,
               "w": (b["x1"] - b["x0"]) / w, "h": (b["y1"] - b["y0"]) / h,
               "ko": b["ko"], "tr": b["tr"], "bg": b.get("bg", [255, 255, 255])} for b in boxes]
        out = {"w": w, "h": h, "boxes": fb}
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(out, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
        return out
    except Exception:
        return {"w": 0, "h": 0, "boxes": []}


# ====== FastAPI ======
app = FastAPI(title="Penerjemah Manhwa")


@app.get("/api/list")
def api_list():
    out = []
    for s in daftar_manhwa():
        info = info_manhwa(s)
        out.append({"slug": s, "title_en": info["title_en"], "title_ko": info["title_ko"],
                    "title_display": info["title_display"],
                    "cover_url": cover_url(s), "chapters": len(daftar_chapter(s))})
    return out


@app.get("/api/manhwa/{slug}")
def api_manhwa(slug: str):
    info = info_manhwa(slug)
    chs = [{"id": i, "name": nama_chapter(p)} for i, p in enumerate(daftar_chapter(slug))]
    return {"slug": slug, "title_en": info["title_en"], "title_ko": info["title_ko"],
            "title_display": info["title_display"], "description": info["description"],
            "cover_url": cover_url(slug), "chapters": chs}


@app.get("/api/cover/{slug}")
def api_cover(slug: str):
    return FileResponse(cover_file(slug), headers={"Cache-Control": "no-cache"})


@app.get("/api/chapter/{slug}/{ch}")
def api_chapter(slug: str, ch: int):
    chs = daftar_chapter(slug)
    if ch < 0 or ch >= len(chs):
        return JSONResponse({"error": "chapter tidak ada"}, status_code=404)
    pages = ekstrak_halaman(slug, chs[ch])
    return {"slug": slug, "ch": ch, "name": nama_chapter(chs[ch]), "count": len(pages)}


@app.get("/api/page/{slug}/{ch}/{idx}")
def api_page(slug: str, ch: int, idx: int, lang: str = "id", raw: int = 0):
    f = halaman_file(slug, ch, idx, lang, bool(raw))
    if not f:
        return JSONResponse({"error": "halaman tidak ada"}, status_code=404)
    return FileResponse(f, headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/pagedata/{slug}/{ch}/{idx}")
def api_pagedata(slug: str, ch: int, idx: int, lang: str = "id"):
    d = data_halaman(slug, ch, idx, lang)
    if d is None:
        return JSONResponse({"error": "halaman tidak ada"}, status_code=404)
    return d


def _simpan_cover(folder, upload):
    if not upload:
        return None
    try:
        data = upload.file.read()
        if not data:
            return None
        Image.open(io.BytesIO(data)).convert("RGB").save(os.path.join(folder, "cover.jpg"))
        return "cover.jpg"
    except Exception:
        return None


@app.post("/api/admin/add")
def api_admin_add(nama: str = Form(...), deskripsi: str = Form(""),
                  cover: UploadFile = File(None)):
    nama = (nama or "").strip()
    if not nama:
        return JSONResponse({"ok": False, "msg": "Nama kosong."}, status_code=400)
    slug = slugify(nama)
    folder = os.path.join(DIR_DATA, slug)
    os.makedirs(folder, exist_ok=True)
    d = {"title_ko": nama, "title_en": terjemah_judul(nama), "description": deskripsi or ""}
    c = _simpan_cover(folder, cover)
    if c:
        d["cover"] = c
    _tulis_info_json(folder, d)
    return {"ok": True, "msg": f"Manhwa '{nama}' tersimpan.", "slug": slug}


@app.post("/api/admin/meta")
def api_admin_meta(slug: str = Form(...), deskripsi: str = Form(""),
                   judul_en: str = Form(""), judul_ko: str = Form(""),
                   cover: UploadFile = File(None)):
    folder = os.path.join(DIR_DATA, slug)
    if not os.path.isdir(folder):
        return JSONResponse({"ok": False, "msg": "Folder tak ditemukan."}, status_code=404)
    d = _baca_info_json(folder)
    d.setdefault("title_ko", slug)
    if judul_ko is not None and judul_ko.strip():
        d["title_ko"] = judul_ko.strip()
    if judul_en is not None and judul_en.strip():
        d["title_en"] = judul_en.strip()
    elif not d.get("title_en"):
        d["title_en"] = terjemah_judul(d["title_ko"])
    if deskripsi is not None and deskripsi.strip():
        d["description"] = deskripsi.strip()
    c = _simpan_cover(folder, cover)
    if c:
        d["cover"] = c
    _tulis_info_json(folder, d)
    return {"ok": True, "msg": f"Info '{d.get('title_en', slug)}' tersimpan.", "cover_saved": bool(c)}


@app.post("/api/admin/upload")
def api_admin_upload(slug: str = Form(...), file: UploadFile = File(...)):
    folder = os.path.join(DIR_DATA, slug)
    if not os.path.isdir(folder):
        return JSONResponse({"ok": False, "msg": "Pilih manhwa yang valid."}, status_code=404)
    nama_file = os.path.basename(file.filename or "")
    if not nama_file.lower().endswith((".cbz", ".zip")):
        return JSONResponse({"ok": False, "msg": "File harus .cbz / .zip"}, status_code=400)
    try:
        with open(os.path.join(folder, nama_file), "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        return JSONResponse({"ok": False, "msg": f"Gagal: {e}"}, status_code=500)
    return {"ok": True, "msg": f"'{nama_file}' diupload ke {slug}."}


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


INDEX_HTML = """<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Penerjemah Manhwa</title>
<style>
:root{--bg:#0e0f13;--bg2:#171922;--bg3:#1f2230;--fg:#e8e8ef;--mut:#9aa0b5;--acc:#7c5cff;--acc2:#9d82ff;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}
a{color:inherit;text-decoration:none}
.nav{position:sticky;top:0;z-index:50;display:flex;align-items:center;gap:16px;padding:12px 20px;background:rgba(14,15,19,.92);backdrop-filter:blur(8px);border-bottom:1px solid #23252f}
.nav .brand{font-weight:800;letter-spacing:.3px}
.nav .brand span{color:var(--acc2)}
.nav .sp{flex:1}
.nav a.link{color:var(--mut);font-size:14px;padding:6px 10px;border-radius:8px}
.nav a.link:hover{color:var(--fg);background:var(--bg3)}
.wrap{max-width:1100px;margin:0 auto;padding:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:16px}
.card{background:var(--bg2);border:1px solid #23252f;border-radius:12px;overflow:hidden;transition:.15s;display:block}
.card:hover{transform:translateY(-3px);border-color:var(--acc)}
.card .thumb{aspect-ratio:3/4;background:var(--bg3);overflow:hidden}
.card .thumb img{width:100%;height:100%;object-fit:cover;display:block}
.card .cap{padding:10px}
.card .t{font-weight:700;font-size:14px;line-height:1.25;max-height:2.5em;overflow:hidden}
.card .s{color:var(--mut);font-size:12px;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.card .n{color:var(--acc2);font-size:11px;margin-top:6px}
.detail{display:flex;gap:24px;flex-wrap:wrap}
.detail .dcover{width:230px;aspect-ratio:3/4;border-radius:12px;object-fit:cover;background:var(--bg3)}
.detail .dinfo{flex:1;min-width:260px}
.detail h1{margin:0 0 4px;font-size:26px}
.detail .ko{color:var(--mut);margin-bottom:14px}
.detail .desc{color:#cdd2e4;line-height:1.6;white-space:pre-wrap;margin-bottom:18px}
.chwrap{margin-top:26px;background:var(--bg2);border:1px solid #23252f;border-radius:14px;overflow:hidden}
.chhead{display:flex;align-items:center;justify-content:space-between;padding:16px 18px}
.chhead b{font-size:18px}
.sortbtn{background:var(--bg3);color:var(--fg);border:1px solid #2a2d3b;border-radius:8px;padding:7px 13px;cursor:pointer;font:inherit;font-size:13px}
.sortbtn:hover{border-color:var(--acc)}
.chsearch{display:block;width:calc(100% - 36px);margin:0 18px 8px;background:var(--bg3);color:var(--fg);border:1px solid #2a2d3b;border-radius:10px;padding:11px 13px;font:inherit}
.chsearch::placeholder{color:var(--mut)}
.chlist{max-height:560px;overflow:auto;margin-top:6px}
.chrow{display:flex;align-items:center;justify-content:space-between;padding:15px 18px;border-top:1px solid #1c1e27;font-size:15px;cursor:pointer;transition:.1s}
.chrow:hover{background:var(--bg3);padding-left:24px}
.chrow .meta{color:var(--mut);font-size:12px}
.btn{background:var(--acc);color:#fff;border:none;border-radius:10px;padding:10px 16px;font-weight:600;cursor:pointer}
.btn:hover{background:var(--acc2)}
.rbar{position:sticky;top:53px;z-index:40;display:flex;align-items:center;gap:12px;padding:10px 20px;background:rgba(14,15,19,.92);backdrop-filter:blur(8px);border-bottom:1px solid #23252f}
.rbar .title{font-weight:700;font-size:14px}
.rbar .sp{flex:1}
.rbar select,.rbar label{font-size:13px;color:var(--mut)}
.rbar select{background:var(--bg3);color:var(--fg);border:1px solid #2a2d3b;border-radius:8px;padding:6px 8px}
.toggle{display:flex;align-items:center;gap:6px;cursor:pointer;user-select:none}
.reader{max-width:820px;margin:0 auto;padding:0 0 80px}
.page{position:relative;margin:0}
.imgwrap{position:relative;width:100%;min-height:40px;background:#000}
.imgwrap img{width:100%;display:block}
.ov{position:absolute;inset:0;pointer-events:none}
.reader.rawonly .ov{display:none}
.tbox{position:absolute;background:#fff;color:#111;display:flex;align-items:center;justify-content:center;text-align:center;overflow:hidden;border-radius:3px;box-sizing:border-box;padding:1px;pointer-events:auto}
.tbox .tt{width:100%;line-height:1.12;outline:none;word-break:break-word;white-space:pre-wrap}
.tbox .del,.tbox .restore{position:absolute;top:-10px;width:20px;height:20px;border-radius:50%;border:none;cursor:pointer;font-size:12px;line-height:20px;padding:0;display:none;z-index:5}
.tbox .del{right:-10px;background:#e0556b;color:#fff}
.tbox .restore{left:-10px;background:#3aa76d;color:#fff}
.tbox .mv,.tbox .rs{position:absolute;display:none;z-index:6}
.tbox .mv{top:-11px;left:-11px;width:22px;height:22px;border-radius:50%;background:var(--acc);cursor:move}
.tbox .rs{right:-8px;bottom:-8px;width:17px;height:17px;border-radius:3px;background:var(--acc2);cursor:nwse-resize}
.tbox .col{position:absolute;bottom:-11px;left:-11px;width:22px;height:22px;border:none;border-radius:50%;padding:0;cursor:pointer;display:none;z-index:6}
.tbox .rb{position:absolute;top:-11px;left:50%;transform:translateX(-50%);width:22px;height:22px;border-radius:50%;border:none;cursor:pointer;font-size:12px;line-height:22px;padding:0;display:none;z-index:7;background:#d9a441;color:#fff}
.reader.edit .tbox:not(.gone) .mv,.reader.edit .tbox:not(.gone) .rs,.reader.edit .tbox:not(.gone) .col,.reader.edit .tbox:not(.gone) .rb{display:block}
.tbox.gone{display:none}
.reader.edit .tbox{outline:2px solid var(--acc);overflow:visible}
.reader.edit .tbox:not(.gone) .del{display:block}
.reader.edit .tbox.gone{display:flex;background:rgba(255,255,255,.05);outline:2px dashed #888}
.reader.edit .tbox.gone .tt{opacity:.3}
.reader.edit .tbox.gone .restore{display:block}
.pstat{position:absolute;top:8px;left:8px;display:flex;align-items:center;gap:8px;background:rgba(0,0,0,.6);color:var(--mut);font-size:12px;padding:5px 9px;border-radius:8px;z-index:6}
.spin{width:20px;height:20px;border:3px solid #2c3042;border-top-color:var(--acc2);border-radius:50%;animation:sp 1s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
.loading,.empty{padding:60px 20px;text-align:center;color:var(--mut)}
.form{background:var(--bg2);border:1px solid #23252f;border-radius:12px;padding:18px;margin-bottom:18px;max-width:560px}
.form h3{margin:0 0 12px}
.form label.f{display:block;font-size:13px;color:var(--mut);margin:10px 0 4px}
.form input[type=text],.form textarea,.form select,.form input[type=file]{width:100%;background:var(--bg3);color:var(--fg);border:1px solid #2a2d3b;border-radius:8px;padding:9px 10px;font:inherit}
.form textarea{min-height:80px;resize:vertical}
.msg{margin-top:10px;font-size:13px}
.back{color:var(--mut);font-size:14px;cursor:pointer;display:inline-block;margin-bottom:14px}
.back:hover{color:var(--fg)}
.hint{max-width:820px;margin:8px auto 0;color:var(--mut);font-size:12px;padding:0 4px}
</style>
</head>
<body>
<div class="nav">
  <a class="brand" href="#/">\U0001F4DA Manhwa<span>TL</span></a>
  <div class="sp"></div>
  <a class="link" href="#/">Koleksi</a>
  <a class="link" href="#/admin">Admin</a>
</div>
<div id="app"></div>
<script>
const app=document.getElementById('app');
let LANG=localStorage.getItem('lang')||'id';
const esc=s=>(s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const getJSON=u=>fetch(u).then(r=>r.json());
function lumOf(r,g,b){return 0.299*r+0.587*g+0.114*b;}
function fgForBg(r,g,b){return lumOf(r,g,b)>140?'#000000':'#ffffff';}
function hexToRgb(h){h=(h||'#ffffff').replace('#','');return [parseInt(h.substr(0,2),16)||0,parseInt(h.substr(2,2),16)||0,parseInt(h.substr(4,2),16)||0];}
function rgbToHex(a){return '#'+[a[0],a[1],a[2]].map(function(v){return ('0'+(Math.max(0,Math.min(255,v|0))).toString(16)).slice(-2);}).join('');}

function route(){
  const h=(location.hash||'#/').replace(/^#/,'');
  const p=h.split('/').filter(Boolean);
  if(p[0]==='m') return viewDetail(decodeURIComponent(p[1]));
  if(p[0]==='r') return viewReader(decodeURIComponent(p[1]), parseInt(p[2]||'0',10));
  if(p[0]==='admin') return viewAdmin();
  return viewHome();
}

async function viewHome(){
  app.innerHTML='<div class="loading">Memuat koleksi\u2026</div>';
  let list=[];
  try{list=await getJSON('/api/list');}catch(e){app.innerHTML='<div class="empty">Gagal memuat.</div>';return;}
  if(!list.length){app.innerHTML='<div class="empty">Belum ada manhwa. Tambah lewat <a href="#/admin" style="color:var(--acc2)">Admin</a>.</div>';return;}
  app.innerHTML='<div class="wrap"><div class="grid">'+list.map(m=>
    '<a class="card" href="#/m/'+encodeURIComponent(m.slug)+'">'+
      '<div class="thumb"><img loading="lazy" src="'+m.cover_url+'"></div>'+
      '<div class="cap"><div class="t">'+esc(m.title_en)+'</div>'+
      '<div class="s">'+esc(m.title_ko)+'</div>'+
      '<div class="n">'+m.chapters+' chapter</div></div></a>'
  ).join('')+'</div></div>';
}

async function viewDetail(slug){
  app.innerHTML='<div class="loading">Memuat\u2026</div>';
  const d=await getJSON('/api/manhwa/'+encodeURIComponent(slug));
  const chapters=d.chapters||[];
  app.innerHTML='<div class="wrap">'+
    '<a class="back" href="#/">\u2190 Koleksi</a>'+
    '<div class="detail"><img class="dcover" src="'+d.cover_url+'">'+
    '<div class="dinfo"><h1>'+esc(d.title_en)+'</h1>'+
    '<div class="ko">\U0001F1F0\U0001F1F7 '+esc(d.title_ko)+'</div>'+
    '<div class="desc">'+(esc(d.description)||'<span style="color:var(--mut)">Belum ada deskripsi.</span>')+'</div>'+
    '</div></div>'+
    '<div class="chwrap"><div class="chhead"><b>'+chapters.length+' Chapter</b>'+
      '<button class="sortbtn" id="sortbtn">\u2195 Terbaru</button></div>'+
      '<input class="chsearch" id="chsearch" placeholder="Cari chapter\u2026">'+
      '<div class="chlist" id="chlist"></div></div>'+
    '</div>';
  let desc=true;
  function render(){
    const q=(document.getElementById('chsearch').value||'').toLowerCase();
    let arr=chapters.filter(c=>String(c.name).toLowerCase().indexOf(q)>=0);
    arr=arr.slice().sort((a,b)=>desc?b.id-a.id:a.id-b.id);
    document.getElementById('chlist').innerHTML=arr.map(c=>
      '<a class="chrow" href="#/r/'+encodeURIComponent(slug)+'/'+c.id+'"><span>'+esc(c.name)+'</span><span class="meta">#'+(c.id+1)+'</span></a>'
    ).join('')||'<div style="padding:16px;color:var(--mut)">Tidak ada chapter.</div>';
  }
  document.getElementById('chsearch').oninput=render;
  document.getElementById('sortbtn').onclick=function(){desc=!desc;this.textContent=desc?'\u2195 Terbaru':'\u2195 Terlama';render();};
  render();
}

async function viewReader(slug, ch){
  app.innerHTML='<div class="rbar"><a class="back" href="#/m/'+encodeURIComponent(slug)+'" style="margin:0">\u2190 Chapter</a>'+
    '<span class="title" id="rtitle">Memuat\u2026</span><div class="sp"></div>'+
    '<button class="sortbtn" id="redit">\u270f\ufe0f Edit</button>'+
    '<button class="sortbtn" id="rreset" style="display:none">\u21ba Reset</button>'+
    '<label class="toggle"><input type="checkbox" id="rraw"> Raw</label>'+
    '<select id="rlang"><option value="id">Indonesia</option><option value="en">English</option></select>'+
    '</div><div class="reader" id="reader"><div id="pages"></div></div>'+
    '<div class="hint" id="rhint"></div>';
  const reader=document.getElementById('reader');
  const pagesEl=document.getElementById('pages');
  const langSel=document.getElementById('rlang'); langSel.value=LANG;
  const rawChk=document.getElementById('rraw');
  const editBtn=document.getElementById('redit');
  const meta=await getJSON('/api/chapter/'+encodeURIComponent(slug)+'/'+ch);
  if(meta.error){pagesEl.innerHTML='<div class="empty">'+meta.error+'</div>';return;}
  document.getElementById('rtitle').textContent=meta.name+' \u00b7 '+meta.count+' halaman';
  let token=0, editMode=false;
  function ekKey(i){return 'mtl:'+LANG+':'+slug+':'+ch+':'+i;}
  function loadEdits(i){try{return JSON.parse(localStorage.getItem(ekKey(i)))||{t:{},d:{}};}catch(e){return {t:{},d:{}};}}
  function saveEdits(i,o){try{localStorage.setItem(ekKey(i),JSON.stringify(o));}catch(e){}}
  function setEditable(scope,on){scope.querySelectorAll('.tbox:not(.gone) .tt').forEach(function(tt){tt.contentEditable=on?'true':'false';});}
  function fitBoxes(ov){
    requestAnimationFrame(function(){
      ov.querySelectorAll('.tbox').forEach(function(box){
        const tt=box.querySelector('.tt'); if(!tt) return;
        let fs=Math.max(9,Math.min(26,box.clientHeight*0.6));
        tt.style.fontSize=fs+'px'; let g=0;
        while((tt.scrollHeight>box.clientHeight+1||tt.scrollWidth>box.clientWidth+1)&&fs>7&&g<40){fs--;tt.style.fontSize=fs+'px';g++;}
      });
    });
  }
  function renderOverlay(i,d){
    const pg=pagesEl.children[i]; if(!pg) return;
    pg._data=d;
    const ov=pg.querySelector('.ov'); if(!ov) return;
    const ed=loadEdits(i);
    const boxes=(d&&d.boxes)||[];
    ov.innerHTML=boxes.map(function(b,bi){
      const txt=(ed.t&&ed.t[bi]!=null)?ed.t[bi]:b.tr;
      const gone=(ed.d&&ed.d[bi])?' gone':'';
      const g=(ed.g&&ed.g[bi])?ed.g[bi]:null;
      const bx=g?g.x:b.x, by=g?g.y:b.y, bw=g?g.w:b.w, bh=g?g.h:b.h;
      const defc=(ed.c&&ed.c[bi])?ed.c[bi]:rgbToHex(b.bg||[255,255,255]);
      const rgb=hexToRgb(defc); const fg=fgForBg(rgb[0],rgb[1],rgb[2]);
      return '<div class="tbox'+gone+'" data-bi="'+bi+'" title="'+esc(b.ko)+'" style="left:'+(bx*100)+'%;top:'+(by*100)+'%;width:'+(bw*100)+'%;height:'+(bh*100)+'%;background:'+defc+';color:'+fg+'">'+
        '<span class="tt">'+esc(txt)+'</span><button class="del" type="button">\u00d7</button><button class="restore" type="button">\u21ba</button><button class="rb" type="button" title="Reset kotak ini">\u21ba</button><span class="mv"></span><span class="rs"></span><input class="col" type="color" value="'+defc+'"></div>';
    }).join('');
    fitBoxes(ov);
    if(editMode) setEditable(ov,true);
  }
  function build(){
    const my=++token;
    pagesEl.innerHTML='';
    for(let i=0;i<meta.count;i++){
      const pg=document.createElement('div'); pg.className='page'; pg.dataset.pi=i;
      pg.innerHTML='<div class="imgwrap"><div class="ov"></div></div><div class="pstat"><div class="spin"></div>memuat hal '+(i+1)+'</div>';
      pagesEl.appendChild(pg);
    }
    loadRaw(0,my); loadData(0,my);
  }
  function loadRaw(i,my){
    if(my!==token||i>=meta.count) return;
    const pg=pagesEl.children[i]; const iw=pg.querySelector('.imgwrap');
    const img=new Image();
    img.onload=function(){ if(my!==token) return; iw.insertBefore(img,iw.firstChild); loadRaw(i+1,my); };
    img.onerror=function(){ if(my!==token) return; loadRaw(i+1,my); };
    img.src='/api/page/'+encodeURIComponent(slug)+'/'+ch+'/'+i+'?raw=1';
  }
  function loadData(i,my){
    if(my!==token||i>=meta.count) return;
    getJSON('/api/pagedata/'+encodeURIComponent(slug)+'/'+ch+'/'+i+'?lang='+LANG).then(function(d){
      if(my!==token) return;
      renderOverlay(i,d);
      const st=pagesEl.children[i].querySelector('.pstat'); if(st) st.remove();
      loadData(i+1,my);
    }).catch(function(){ if(my!==token) return; const st=pagesEl.children[i]&&pagesEl.children[i].querySelector('.pstat'); if(st) st.remove(); loadData(i+1,my); });
  }
  pagesEl.addEventListener('click',function(e){
    const del=e.target.closest('.del'); const res=e.target.closest('.restore'); const rb=e.target.closest('.rb');
    if(!del&&!res&&!rb) return;
    const box=e.target.closest('.tbox'); const pg=e.target.closest('.page'); if(!box||!pg) return;
    const i=parseInt(pg.dataset.pi,10); const bi=box.dataset.bi; const ed=loadEdits(i);
    if(rb){ if(ed.t)delete ed.t[bi]; if(ed.g)delete ed.g[bi]; if(ed.c)delete ed.c[bi]; if(ed.d)delete ed.d[bi]; saveEdits(i,ed); if(pg._data)renderOverlay(i,pg._data); return; }
    ed.d=ed.d||{};
    if(del){ed.d[bi]=1;box.classList.add('gone');}
    else{delete ed.d[bi];box.classList.remove('gone');if(editMode)setEditable(box,true);}
    saveEdits(i,ed);
  });
  pagesEl.addEventListener('focusout',function(e){
    const tt=e.target.closest?e.target.closest('.tt'):null; if(!tt) return;
    const box=tt.closest('.tbox'); const pg=tt.closest('.page'); if(!box||!pg) return;
    const i=parseInt(pg.dataset.pi,10); const bi=box.dataset.bi; const ed=loadEdits(i); ed.t=ed.t||{};
    ed.t[bi]=tt.textContent; saveEdits(i,ed);
  });
  pagesEl.addEventListener('pointerdown',function(e){
    const mv=e.target.closest('.mv'); const rs=e.target.closest('.rs');
    if(!mv&&!rs) return;
    e.preventDefault();
    const box=e.target.closest('.tbox'); const pg=e.target.closest('.page'); if(!box||!pg) return;
    const iw=pg.querySelector('.imgwrap'); const rect=iw.getBoundingClientRect();
    if(!rect.width||!rect.height) return;
    const i=parseInt(pg.dataset.pi,10); const bi=box.dataset.bi;
    const sx=e.clientX, sy=e.clientY;
    const x0=box.offsetLeft, y0=box.offsetTop, w0=box.offsetWidth, h0=box.offsetHeight;
    const mode=rs?'rs':'mv';
    function mvFn(ev){
      const dx=ev.clientX-sx, dy=ev.clientY-sy;
      if(mode==='mv'){ box.style.left=((x0+dx)/rect.width*100)+'%'; box.style.top=((y0+dy)/rect.height*100)+'%'; }
      else { box.style.width=(Math.max(14,w0+dx)/rect.width*100)+'%'; box.style.height=(Math.max(12,h0+dy)/rect.height*100)+'%'; }
    }
    function upFn(){
      document.removeEventListener('pointermove',mvFn); document.removeEventListener('pointerup',upFn);
      const ed=loadEdits(i); ed.g=ed.g||{};
      ed.g[bi]={x:box.offsetLeft/rect.width, y:box.offsetTop/rect.height, w:box.offsetWidth/rect.width, h:box.offsetHeight/rect.height};
      saveEdits(i,ed); fitBoxes(box.parentNode);
    }
    document.addEventListener('pointermove',mvFn); document.addEventListener('pointerup',upFn);
  });
  pagesEl.addEventListener('input',function(e){
    const col=e.target.closest?e.target.closest('.col'):null; if(!col) return;
    const box=col.closest('.tbox'); const pg=col.closest('.page'); if(!box||!pg) return;
    const i=parseInt(pg.dataset.pi,10); const bi=box.dataset.bi;
    const hex=col.value; const rgb=hexToRgb(hex); const fg=fgForBg(rgb[0],rgb[1],rgb[2]);
    box.style.background=hex; box.style.color=fg;
    const ed=loadEdits(i); ed.c=ed.c||{}; ed.c[bi]=hex; saveEdits(i,ed);
  });
  function resetChapter(){
    if(!window.confirm('Reset semua editan (teks, posisi, ukuran, warna, hapus) di chapter ini ke hasil asli?')) return;
    for(let i=0;i<meta.count;i++){ localStorage.removeItem(ekKey(i)); }
    build();
  }
  document.getElementById('rreset').onclick=resetChapter;
  editBtn.onclick=function(){ editMode=!editMode; reader.classList.toggle('edit',editMode); editBtn.textContent=editMode?'\u2705 Selesai':'\u270f\ufe0f Edit'; document.getElementById('rreset').style.display=editMode?'':'none'; setEditable(pagesEl,editMode); document.getElementById('rhint').textContent=editMode?'Edit: klik teks benerin \u00b7 geser (bulatan kiri-atas) \u00b7 ubah ukuran (kanan-bawah) \u00b7 warna (kiri-bawah) \u00b7 reset 1 kotak (\u21ba atas-tengah) \u00b7 buang SFX (\u00d7) \u00b7 tombol Reset = reset semua. Tersimpan otomatis.':''; };
  rawChk.onchange=function(){ reader.classList.toggle('rawonly',rawChk.checked); };
  langSel.onchange=function(){ LANG=langSel.value; localStorage.setItem('lang',LANG); build(); };
  let rt=null;
  window.addEventListener('resize',function(){ clearTimeout(rt); rt=setTimeout(function(){ pagesEl.querySelectorAll('.ov').forEach(fitBoxes); },200); });
  build();
}

async function fillManhwaSelect(sel){
  const cur=sel.value;
  const list=await getJSON('/api/list');
  sel.innerHTML=list.map(m=>'<option value="'+esc(m.slug)+'">'+esc(m.title_display)+'</option>').join('');
  if(cur) sel.value=cur;
}
async function loadMeta(slug){
  if(!slug) return;
  try{
    const d=await getJSON('/api/manhwa/'+encodeURIComponent(slug));
    const en=document.getElementById('meta_en'); if(en) en.value=d.title_en||'';
    const ko=document.getElementById('meta_ko'); if(ko) ko.value=d.title_ko||'';
    const ds=document.getElementById('meta_desc'); if(ds) ds.value=d.description||'';
  }catch(e){}
}

function viewAdmin(){
  app.innerHTML='<div class="wrap"><a class="back" href="#/">\u2190 Koleksi</a>'+
  '<h2>Admin</h2>'+
  '<form class="form" id="fmeta"><h3>\u270f\ufe0f Edit Manhwa</h3>'+
    '<label class="f">Manhwa</label><select name="slug" id="meta_slug"></select>'+
    '<label class="f">Judul (English)</label><input type="text" name="judul_en" id="meta_en">'+
    '<label class="f">Judul asli (Korea)</label><input type="text" name="judul_ko" id="meta_ko">'+
    '<label class="f">Deskripsi</label><textarea name="deskripsi" id="meta_desc"></textarea>'+
    '<label class="f">Cover (opsional)</label><input type="file" name="cover" accept="image/*">'+
    '<div style="margin-top:12px"><button class="btn">Simpan Info</button></div><div class="msg" id="m_meta"></div></form>'+
  '<form class="form" id="fadd"><h3>\u2795 Tambah Manhwa Baru</h3>'+
    '<label class="f">Nama manhwa</label><input type="text" name="nama">'+
    '<label class="f">Deskripsi</label><textarea name="deskripsi"></textarea>'+
    '<label class="f">Cover (opsional)</label><input type="file" name="cover" accept="image/*">'+
    '<div style="margin-top:12px"><button class="btn">Tambah</button></div><div class="msg" id="m_add"></div></form>'+
  '<form class="form" id="fup"><h3>\u2b06\ufe0f Upload Chapter (.cbz)</h3>'+
    '<label class="f">Manhwa</label><select name="slug" id="up_slug"></select>'+
    '<label class="f">File .cbz / .zip</label><input type="file" name="file" accept=".cbz,.zip">'+
    '<div style="margin-top:12px"><button class="btn">Upload</button></div><div class="msg" id="m_up"></div></form>'+
  '</div>';
  const metaSel=document.getElementById('meta_slug');
  fillManhwaSelect(metaSel).then(function(){loadMeta(metaSel.value);});
  fillManhwaSelect(document.getElementById('up_slug'));
  metaSel.onchange=function(){loadMeta(metaSel.value);};
  bindForm('fmeta','/api/admin/meta','m_meta');
  bindForm('fadd','/api/admin/add','m_add');
  bindForm('fup','/api/admin/upload','m_up');
}

function bindForm(id, url, msgId){
  const f=document.getElementById(id);
  f.onsubmit=async function(e){
    e.preventDefault();
    const msg=document.getElementById(msgId); msg.textContent='Memproses\u2026'; msg.style.color='var(--mut)';
    try{
      const r=await fetch(url,{method:'POST',body:new FormData(f)});
      const j=await r.json();
      msg.textContent=(j.ok?'\u2705 ':'\u26a0\ufe0f ')+(j.msg||'');
      msg.style.color=j.ok?'#5fd38a':'#ff8080';
      if(j.ok){fillManhwaSelect(document.getElementById('meta_slug'));fillManhwaSelect(document.getElementById('up_slug'));if(msgId==='m_meta'){const ms=document.getElementById('meta_slug');if(ms)loadMeta(ms.value);}}
    }catch(err){msg.textContent='\u26a0\ufe0f '+err;msg.style.color='#ff8080';}
  };
}

window.addEventListener('hashchange', route);
route();
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
