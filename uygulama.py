import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import numpy as np
import cv2
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import algorithms as alg

# =============================================================
# GLOBAL DEĞİŞKENLER
# Görüntüleri tüm fonksiyonların erişebileceği şekilde saklıyoruz
# =============================================================
orijinal_img = None   # yüklenen resim, hiç değişmez
islenmis_img = None   # işlem sonucu
ikinci_img   = None   # aritmetik işlemler için 2. resim


# =============================================================
# GÖRÜNTÜYÜ EKRANDA GÖSTERME
# numpy dizisini → PIL → Tkinter'a çeviriyor
# =============================================================
def goruntu_goster(img, etiket):
    if img is None:
        return

    etiket.update_idletasks()
    max_w = max(etiket.winfo_width() - 8, 300)
    max_h = max(etiket.winfo_height() - 8, 300)

    h, w = img.shape[:2]
    olcek = min(max_w / w, max_h / h, 1.0)

    if olcek < 1.0:
        yeni_w = max(int(w * olcek), 1)
        yeni_h = max(int(h * olcek), 1)
        gosterilecek = alg.resize_nearest(img, yeni_h, yeni_w)
    else:
        gosterilecek = img

    # PIL sadece numpy → PhotoImage dönüşümü için kullanılıyor
    if len(gosterilecek.shape) == 2:
        pil_img = Image.fromarray(gosterilecek.astype(np.uint8))
    else:
        pil_img = Image.fromarray(gosterilecek[:, :, ::-1].astype(np.uint8))

    foto = ImageTk.PhotoImage(pil_img)
    etiket.configure(image=foto, text="")
    etiket.image = foto  # referansı sakla, Python silmesin


# =============================================================
# TEMEL DOSYA İŞLEMLERİ
# =============================================================
def resim_yukle():
    global orijinal_img, islenmis_img
    yol = filedialog.askopenfilename(
        filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp *.tif"),
                   ("Tüm Dosyalar", "*.*")])
    if not yol:
        return
    img = cv2.imread(yol)
    if img is None:
        messagebox.showerror("Hata", "Resim okunamadı!")
        return
    orijinal_img = img
    islenmis_img = img.copy()
    goruntu_goster(orijinal_img, etiket_orijinal)
    goruntu_goster(islenmis_img, etiket_islenmis)


def resim_kaydet():
    if islenmis_img is None:
        messagebox.showwarning("Uyarı", "Kaydedilecek işlenmiş resim yok!")
        return
    yol = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
    if yol:
        cv2.imwrite(yol, islenmis_img)
        messagebox.showinfo("Kaydedildi", "Resim başarıyla kaydedildi.")


def sifirla():
    global islenmis_img
    if orijinal_img is not None:
        islenmis_img = orijinal_img.copy()
        goruntu_goster(islenmis_img, etiket_islenmis)


# =============================================================
# ALGORİTMA UYGULAMA — merkezi fonksiyon
# Tüm işlem butonları bu fonksiyonu çağırır
# =============================================================
def islemi_uygula(fonksiyon):
    global islenmis_img
    if orijinal_img is None:
        messagebox.showwarning("Uyarı", "Önce bir resim yükleyin!")
        return
    try:
        sonuc = fonksiyon(orijinal_img)
        islenmis_img = sonuc
        goruntu_goster(sonuc, etiket_islenmis)
    except Exception as hata:
        messagebox.showerror("Hata", str(hata))


# =============================================================
# 1 - GRİ DÖNÜŞÜM & BİNARY
# =============================================================
def gri_donusum():
    islemi_uygula(alg.to_grayscale)

def binary_128():
    islemi_uygula(lambda x: alg.to_binary(x, 128))

def binary_ozel():
    t = simpledialog.askinteger("Eşik", "Eşik değeri (0-255):",
                                initialvalue=128, minvalue=0, maxvalue=255)
    if t is not None:
        islemi_uygula(lambda x: alg.to_binary(x, t))


# =============================================================
# 2 - GEOMETRİK İŞLEMLER
# =============================================================
def donur_90():
    islemi_uygula(lambda x: alg.rotate_image(x, 90))

def donur_180():
    islemi_uygula(lambda x: alg.rotate_image(x, 180))

def donur_ozel():
    aci = simpledialog.askfloat("Döndürme Açısı", "Açı (derece):", initialvalue=45.0)
    if aci is not None:
        islemi_uygula(lambda x: alg.rotate_image(x, aci))

def kirp_merkez():
    def kirp(img):
        h, w = img.shape[:2]
        return alg.crop_image(img, w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    islemi_uygula(kirp)

def zoom_in():
    islemi_uygula(lambda x: alg.resize_bilinear(x, x.shape[0] * 2, x.shape[1] * 2))

def zoom_out():
    islemi_uygula(lambda x: alg.resize_bilinear(x, x.shape[0] // 2, x.shape[1] // 2))


# =============================================================
# 3 - RENK UZAYI
# =============================================================
def bgr_hsv():
    islemi_uygula(alg.bgr_to_hsv)

def hsv_bgr():
    global islenmis_img
    if islenmis_img is None or len(islenmis_img.shape) != 3:
        messagebox.showwarning("Uyarı", "Önce BGR→HSV dönüşümü yapın!")
        return
    sonuc = alg.hsv_to_bgr(islenmis_img)
    islenmis_img = sonuc
    goruntu_goster(sonuc, etiket_islenmis)

def bgr_rgb():
    islemi_uygula(alg.bgr_to_rgb)


# =============================================================
# 4 - HİSTOGRAM
# =============================================================
def histogram_germe():
    islemi_uygula(alg.histogram_stretch)

def histogram_goster():
    if orijinal_img is None:
        messagebox.showwarning("Uyarı", "Önce bir resim yükleyin!")
        return

    # Eski histogram varsa temizle
    for w in cerceve_histogram.winfo_children():
        w.destroy()
    plt.close("all")

    orig_hist = alg.compute_histogram(orijinal_img)
    isle_hist = alg.compute_histogram(islenmis_img) if islenmis_img is not None else orig_hist

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 1.8), dpi=85)

    ax1.bar(range(256), orig_hist, width=1, color="steelblue")
    ax1.set_title("Orijinal Histogram", fontsize=9)
    ax1.set_xlim(0, 255)

    ax2.bar(range(256), isle_hist, width=1, color="tomato")
    ax2.set_title("İşlenmiş Histogram", fontsize=9)
    ax2.set_xlim(0, 255)

    plt.tight_layout()

    canvas = FigureCanvasTkAgg(fig, master=cerceve_histogram)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


# =============================================================
# 5 - ARİTMETİK İŞLEMLER (iki ayrı resim)
# =============================================================
def ikinci_resim_yukle():
    global ikinci_img
    yol = filedialog.askopenfilename(
        title="İkinci Resmi Seçin",
        filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp *.tif")])
    if not yol:
        return
    img = cv2.imread(yol)
    if img is None:
        messagebox.showerror("Hata", "İkinci resim okunamadı!")
        return
    ikinci_img = img
    messagebox.showinfo("Bilgi", f"İkinci resim yüklendi:\n{yol.split('/')[-1]}")

def resim_topla():
    global islenmis_img
    if orijinal_img is None:
        messagebox.showwarning("Uyarı", "Önce 1. resmi yükleyin!")
        return
    if ikinci_img is None:
        messagebox.showwarning("Uyarı", "'2. Resmi Yükle' ile ikinci resmi yükleyin!")
        return
    sonuc = alg.add_images(orijinal_img, ikinci_img)
    islenmis_img = sonuc
    goruntu_goster(sonuc, etiket_islenmis)

def resim_bol():
    global islenmis_img
    if orijinal_img is None:
        messagebox.showwarning("Uyarı", "Önce 1. resmi yükleyin!")
        return
    if ikinci_img is None:
        messagebox.showwarning("Uyarı", "'2. Resmi Yükle' ile ikinci resmi yükleyin!")
        return
    sonuc = alg.divide_images(orijinal_img, ikinci_img)
    islenmis_img = sonuc
    goruntu_goster(sonuc, etiket_islenmis)


# =============================================================
# 6 - KONTRAST & KONVOLÜSYON
# =============================================================
def kontrast_artir():
    islemi_uygula(lambda x: alg.enhance_contrast(x, 1.5, 20))

def mean_3():
    islemi_uygula(lambda x: alg.mean_filter(x, 3))

def mean_5():
    islemi_uygula(lambda x: alg.mean_filter(x, 5))


# =============================================================
# 7 - EŞİKLEME
# =============================================================
def esikleme_128():
    islemi_uygula(lambda x: alg.single_threshold(x, 128))

def esikleme_ozel():
    t = simpledialog.askinteger("Eşik", "Eşik değeri (0-255):",
                                initialvalue=128, minvalue=0, maxvalue=255)
    if t is not None:
        islemi_uygula(lambda x: alg.single_threshold(x, t))

def otsu():
    global islenmis_img
    if orijinal_img is None:
        messagebox.showwarning("Uyarı", "Önce bir resim yükleyin!")
        return
    sonuc, t = alg.otsu_threshold(orijinal_img)
    islenmis_img = sonuc
    goruntu_goster(sonuc, etiket_islenmis)
    messagebox.showinfo("Otsu", f"Otsu'nun seçtiği eşik değeri: {t}")


# =============================================================
# 8 - KENAR BULMA
# =============================================================
def prewitt():
    islemi_uygula(alg.prewitt_edge)


# =============================================================
# 9 - GÜRÜLTÜ & FİLTRELER
# =============================================================
def gurultu_ekle():
    islemi_uygula(lambda x: alg.add_salt_pepper(x, 0.02))

def mean_temizle():
    islemi_uygula(lambda x: alg.mean_filter(x, 3))

def median_3():
    islemi_uygula(lambda x: alg.median_filter(x, 3))

def median_5():
    islemi_uygula(lambda x: alg.median_filter(x, 5))


# =============================================================
# 10 - KESKİNLEŞTİRME
# =============================================================
def unsharp():
    islemi_uygula(alg.unsharp_mask)


# =============================================================
# 11 - MORFOLOJİK İŞLEMLER
# =============================================================
def genisleme():
    islemi_uygula(lambda x: alg.dilate(x, 3))

def asinma():
    islemi_uygula(lambda x: alg.erode(x, 3))

def acma():
    islemi_uygula(lambda x: alg.morpho_open(x, 3))

def kapama():
    islemi_uygula(lambda x: alg.morpho_close(x, 3))


# =============================================================
# ARAYÜZ KURULUMU
# =============================================================
pencere = tk.Tk()
pencere.title("Görüntü İşleme Uygulaması")
pencere.geometry("1300x850")
pencere.configure(bg="#f0f0f0")

# ── Üst çubuk ──────────────────────────────────────────────
ust = tk.Frame(pencere, bg="#dcdcdc", pady=6)
ust.pack(fill=tk.X)

tk.Button(ust, text="Resim Yükle",     command=resim_yukle,    bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), padx=12, pady=4).pack(side=tk.LEFT, padx=8)
tk.Button(ust, text="Kaydet",          command=resim_kaydet,   bg="#2196F3", fg="white", font=("Arial", 10, "bold"), padx=12, pady=4).pack(side=tk.LEFT, padx=4)
tk.Button(ust, text="Sıfırla",         command=sifirla,        bg="#f44336", fg="white", font=("Arial", 10, "bold"), padx=12, pady=4).pack(side=tk.LEFT, padx=4)
tk.Button(ust, text="Histogram Göster",command=histogram_goster,bg="#9C27B0",fg="white", font=("Arial", 10, "bold"), padx=12, pady=4).pack(side=tk.LEFT, padx=4)

# ── Ana alan ───────────────────────────────────────────────
ana = tk.Frame(pencere, bg="#f0f0f0")
ana.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

# Sol panel — kaydırılabilir buton listesi
sol = tk.Frame(ana, bg="#e8e8e8", width=220, relief=tk.RIDGE, bd=1)
sol.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 6))
sol.pack_propagate(False)

tk.Label(sol, text="İşlemler", bg="#e8e8e8", font=("Arial", 12, "bold")).pack(pady=8)

canvas_sol = tk.Canvas(sol, bg="#e8e8e8", highlightthickness=0)
scrollbar  = ttk.Scrollbar(sol, orient="vertical", command=canvas_sol.yview)
ic_cerceve = tk.Frame(canvas_sol, bg="#e8e8e8")

ic_cerceve.bind("<Configure>", lambda _: canvas_sol.configure(scrollregion=canvas_sol.bbox("all")))
canvas_sol.create_window((0, 0), window=ic_cerceve, anchor="nw")
canvas_sol.configure(yscrollcommand=scrollbar.set)
canvas_sol.bind("<MouseWheel>", lambda e: canvas_sol.yview_scroll(int(-1 * e.delta / 120), "units"))
canvas_sol.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

# Buton ekleme yardımcıları (sadece tekrar önlemek için)
def baslik(metin):
    tk.Label(ic_cerceve, text=metin, bg="#bdbdbd",
             font=("Arial", 9, "bold"), anchor="w", padx=6).pack(fill=tk.X, pady=(6, 1))

def buton(metin, komut):
    tk.Button(ic_cerceve, text=metin, command=komut,
              bg="white", fg="#333333", font=("Arial", 9),
              relief=tk.GROOVE, anchor="w", padx=8, pady=3).pack(fill=tk.X, padx=6, pady=1)

# Butonlar
baslik("Temel Dönüşümler")
buton("Gri Dönüşüm",          gri_donusum)
buton("Binary (t=128)",        binary_128)
buton("Binary (özel eşik)",    binary_ozel)

baslik("Geometrik İşlemler")
buton("90° Döndür",            donur_90)
buton("180° Döndür",           donur_180)
buton("Özel Açı Döndür",       donur_ozel)
buton("Kırp (merkez %50)",     kirp_merkez)
buton("Zoom In x2",            zoom_in)
buton("Zoom Out x0.5",         zoom_out)

baslik("Renk Uzayı")
buton("BGR → HSV",             bgr_hsv)
buton("HSV → BGR",             hsv_bgr)
buton("BGR → RGB",             bgr_rgb)

baslik("Histogram")
buton("Histogram Germe",       histogram_germe)

baslik("Aritmetik İşlemler")
buton("2. Resmi Yükle",        ikinci_resim_yukle)
buton("Resim1 + Resim2",       resim_topla)
buton("Resim1 ÷ Resim2",       resim_bol)

baslik("Kontrast & Konvolüsyon")
buton("Kontrast Artır (α=1.5)",kontrast_artir)
buton("Mean Filtre 3x3",       mean_3)
buton("Mean Filtre 5x5",       mean_5)

baslik("Eşikleme")
buton("Tek Eşikleme (t=128)",  esikleme_128)
buton("Tek Eşikleme (özel t)", esikleme_ozel)
buton("Otsu Eşikleme",         otsu)

baslik("Kenar Bulma")
buton("Prewitt Kenar Bulma",   prewitt)

baslik("Gürültü & Filtreleme")
buton("Salt & Pepper Ekle",    gurultu_ekle)
buton("Mean Filtre (temizle)", mean_temizle)
buton("Median Filtre 3x3",     median_3)
buton("Median Filtre 5x5",     median_5)

baslik("Keskinleştirme")
buton("Unsharp Masking",       unsharp)

baslik("Morfolojik İşlemler")
buton("Genişleme (Dilation)",  genisleme)
buton("Aşınma (Erosion)",      asinma)
buton("Açma (Opening)",        acma)
buton("Kapama (Closing)",      kapama)

# ── Sağ panel ──────────────────────────────────────────────
sag = tk.Frame(ana, bg="#f0f0f0")
sag.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

# Görüntüler yan yana
goruntu_satiri = tk.Frame(sag, bg="#f0f0f0")
goruntu_satiri.pack(fill=tk.BOTH, expand=True, pady=(0, 4))

cerceve_orijinal = tk.LabelFrame(goruntu_satiri, text="Orijinal Görüntü",
                                  font=("Arial", 10, "bold"), bg="#f0f0f0")
cerceve_orijinal.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
etiket_orijinal = tk.Label(cerceve_orijinal, text="Resim yükleyin...",
                             bg="#d9d9d9", font=("Arial", 11))
etiket_orijinal.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

cerceve_islenmis = tk.LabelFrame(goruntu_satiri, text="İşlenmiş Görüntü",
                                  font=("Arial", 10, "bold"), bg="#f0f0f0")
cerceve_islenmis.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))
etiket_islenmis = tk.Label(cerceve_islenmis, text="İşlem seçin...",
                             bg="#d9d9d9", font=("Arial", 11))
etiket_islenmis.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

# Histogram alanı
cerceve_histogram = tk.LabelFrame(sag, text="Histogramlar",
                                   font=("Arial", 10, "bold"), bg="#f0f0f0", height=190)
cerceve_histogram.pack(fill=tk.X)
cerceve_histogram.pack_propagate(False)

# =============================================================
# BAŞLAT
# =============================================================
pencere.mainloop()
