import numpy as np

# ==============================================================
# YARDIMCI: KONVOLÜSYON
# Her filtre fonksiyonu bu fonksiyonu kullanır.
# Hazır cv2.filter2D değil, sıfırdan yazılmıştır.
# ==============================================================

def konvolüsyon_uygula(gri_img, çekirdek):
    çekirdek_h, çekirdek_w = çekirdek.shape
    pad_h = çekirdek_h // 2
    pad_w = çekirdek_w // 2

    # Kenar piksellerinde sorun çıkmaması için padding uygula
    doldurulmus = np.pad(gri_img.astype(float),
                         ((pad_h, pad_h), (pad_w, pad_w)),
                         mode='edge')

    yükseklik, genislik = gri_img.shape
    çıktı = np.zeros((yükseklik, genislik), dtype=float)

    # Çekirdek üzerinde döngü — her adımda tüm görüntüyü numpy ile kaydır
    for ki in range(çekirdek_h):
        for kj in range(çekirdek_w):
            çıktı += doldurulmus[ki:ki + yükseklik, kj:kj + genislik] * çekirdek[ki, kj]

    return np.clip(çıktı, 0, 255).astype(np.uint8)


# ==============================================================
# 1. GRİ DÖNÜŞÜM
# ==============================================================

def to_grayscale(img):
    # Zaten gri ise doğrudan döndür
    if len(img.shape) == 2:
        return img.copy()

    # ITU-R BT.601 ağırlıklı ortalama formülü:
    # Gray = 0.114*B + 0.587*G + 0.299*R
    # OpenCV görüntüleri BGR sırasında tutar (RGB değil)!
    # İnsan gözü yeşile en duyarlı olduğu için G kanalının ağırlığı en yüksek
    gri = (0.114 * img[:, :, 0].astype(float)   # Mavi kanal
         + 0.587 * img[:, :, 1].astype(float)   # Yeşil kanal
         + 0.299 * img[:, :, 2].astype(float))  # Kırmızı kanal

    return np.clip(gri, 0, 255).astype(np.uint8)


# ==============================================================
# 2. BİNARY DÖNÜŞÜM
# ==============================================================

def to_binary(img, esik=128):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    # Eşik değerinden büyük veya eşit piksel → beyaz (255)
    # Eşik değerinden küçük piksel → siyah (0)
    binary = np.zeros_like(gri, dtype=np.uint8)
    binary[gri >= esik] = 255

    return binary


# ==============================================================
# 3. GÖRÜNTÜ DÖNDÜRME
# ==============================================================

def rotate_image(img, açı_derece):
    # Açıyı radyana çevir
    açı = np.radians(açı_derece)
    cos_a = np.cos(açı)
    sin_a = np.sin(açı)

    yükseklik, genislik = img.shape[:2]
    # Merkez nokta
    cx = genislik / 2.0
    cy = yükseklik / 2.0

    # Döndürme sonrası yeni görüntü boyutları (köşeler kesilmesin diye)
    yeni_w = int(abs(genislik * cos_a) + abs(yükseklik * sin_a)) + 1
    yeni_h = int(abs(genislik * sin_a) + abs(yükseklik * cos_a)) + 1
    yeni_cx = yeni_w / 2.0
    yeni_cy = yeni_h / 2.0

    # Çıktı görüntüsündeki her piksel için kaynak koordinatını hesapla (ters eşleme)
    # Ters döndürme matrisi kullanılır: önce merkeze taşı, döndür, geri taşı
    jj, ii = np.meshgrid(np.arange(yeni_w), np.arange(yeni_h))

    dx = jj.astype(float) - yeni_cx
    dy = ii.astype(float) - yeni_cy

    # Ters döndürme formülü
    kaynak_x = np.round(dx * cos_a + dy * sin_a + cx).astype(int)
    kaynak_y = np.round(-dx * sin_a + dy * cos_a + cy).astype(int)

    # Görüntü sınırları içinde kalan pikselleri belirle
    geçerli = ((kaynak_x >= 0) & (kaynak_x < genislik) &
               (kaynak_y >= 0) & (kaynak_y < yükseklik))

    if len(img.shape) == 3:
        çıktı = np.zeros((yeni_h, yeni_w, img.shape[2]), dtype=np.uint8)
    else:
        çıktı = np.zeros((yeni_h, yeni_w), dtype=np.uint8)

    çıktı[geçerli] = img[kaynak_y[geçerli], kaynak_x[geçerli]]

    return çıktı


# ==============================================================
# 4. GÖRÜNTÜ KIRPMA
# ==============================================================

def crop_image(img, x1, y1, x2, y2):
    yükseklik, genislik = img.shape[:2]

    # Koordinatların görüntü sınırlarını aşmamasını sağla
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(genislik, x2)
    y2 = min(yükseklik, y2)

    return img[y1:y2, x1:x2].copy()


# ==============================================================
# 5. YAKLAŞTIRMA / UZAKLAŞTIRMA
# ==============================================================

def resize_nearest(img, yeni_h, yeni_w):
    # En yakın komşu interpolasyonu
    # Her çıktı pikseli için orantılı kaynak piksel hesaplanır, yuvarlanır
    h, w = img.shape[:2]

    jj, ii = np.meshgrid(np.arange(yeni_w), np.arange(yeni_h))

    kaynak_x = np.clip((jj * w / yeni_w).astype(int), 0, w - 1)
    kaynak_y = np.clip((ii * h / yeni_h).astype(int), 0, h - 1)

    return img[kaynak_y, kaynak_x].copy()


def resize_bilinear(img, yeni_h, yeni_w):
    # Bilinear interpolasyon — 4 komşu pikselin ağırlıklı ortalaması
    h, w = img.shape[:2]

    x_oran = (w - 1) / max(yeni_w - 1, 1)
    y_oran = (h - 1) / max(yeni_h - 1, 1)

    jj, ii = np.meshgrid(np.arange(yeni_w), np.arange(yeni_h))

    # Gerçek kaynak koordinatları (ondalıklı)
    x = jj * x_oran
    y = ii * y_oran

    # 4 komşu pikselin koordinatları
    x0 = np.clip(np.floor(x).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    # Ondalık kısımlar (ağırlık için)
    xf = x - np.floor(x)
    yf = y - np.floor(y)

    if len(img.shape) == 3:
        xf = xf[..., np.newaxis]
        yf = yf[..., np.newaxis]

    f = img.astype(float)

    # Bilinear formülü: 4 köşenin mesafeye göre ağırlıklı ortalaması
    sonuç = (f[y0, x0] * (1 - xf) * (1 - yf) +
             f[y0, x1] *      xf  * (1 - yf) +
             f[y1, x0] * (1 - xf) *      yf  +
             f[y1, x1] *      xf  *      yf)

    return np.clip(sonuç, 0, 255).astype(np.uint8)


# ==============================================================
# 6. RENK UZAYI DÖNÜŞÜMLERI
# ==============================================================

def bgr_to_hsv(img):
    # BGR kanallarını [0,1] aralığına normalize et
    f = img.astype(float) / 255.0
    B = f[:, :, 0]
    G = f[:, :, 1]
    R = f[:, :, 2]

    Cmax = np.maximum(np.maximum(R, G), B)
    Cmin = np.minimum(np.minimum(R, G), B)
    delta = Cmax - Cmin

    # Value (parlaklık)
    V = Cmax

    # Saturation (doygunluk)
    S = np.where(Cmax > 0, delta / Cmax, 0.0)

    # Hue (ton) — hangi kanal maksimum olduğuna göre farklı hesap
    H = np.zeros_like(R)
    eps = 1e-10

    mask_r = (Cmax == R) & (delta > eps)
    mask_g = (Cmax == G) & (delta > eps)
    mask_b = (Cmax == B) & (delta > eps)

    H[mask_r] = (60.0 * ((G[mask_r] - B[mask_r]) / delta[mask_r])) % 360.0
    H[mask_g] = 60.0 * ((B[mask_g] - R[mask_g]) / delta[mask_g] + 2.0)
    H[mask_b] = 60.0 * ((R[mask_b] - G[mask_b]) / delta[mask_b] + 4.0)

    # OpenCV uyumlu ölçek: H→[0,179], S→[0,255], V→[0,255]
    H_cikti = (H / 2.0).astype(np.uint8)
    S_cikti = (S * 255.0).astype(np.uint8)
    V_cikti = (V * 255.0).astype(np.uint8)

    return np.stack([H_cikti, S_cikti, V_cikti], axis=2)


def hsv_to_bgr(hsv):
    H = hsv[:, :, 0].astype(float) * 2.0   # [0, 360) aralığına geri çevir
    S = hsv[:, :, 1].astype(float) / 255.0
    V = hsv[:, :, 2].astype(float) / 255.0

    C = V * S
    X = C * (1.0 - np.abs((H / 60.0) % 2.0 - 1.0))
    m = V - C

    R = np.zeros_like(H)
    G = np.zeros_like(H)
    B = np.zeros_like(H)

    # H değerine göre 6 farklı sektör
    for mask, rv, gv, bv in [
        (H < 60,                 C, X, 0),
        ((H >= 60)  & (H < 120), X, C, 0),
        ((H >= 120) & (H < 180), 0, C, X),
        ((H >= 180) & (H < 240), 0, X, C),
        ((H >= 240) & (H < 300), X, 0, C),
        (H >= 300,               C, 0, X),
    ]:
        for dizi, deger in [(R, rv), (G, gv), (B, bv)]:
            if isinstance(deger, np.ndarray):
                dizi[mask] = deger[mask]
            else:
                dizi[mask] = deger

    return np.stack([
        np.clip((B + m) * 255, 0, 255).astype(np.uint8),
        np.clip((G + m) * 255, 0, 255).astype(np.uint8),
        np.clip((R + m) * 255, 0, 255).astype(np.uint8),
    ], axis=2)


def bgr_to_rgb(img):
    # Kanal sırası tersine çevrilir: BGR → RGB
    return img[:, :, ::-1].copy()


# ==============================================================
# 7. HİSTOGRAM & HİSTOGRAM GERME
# ==============================================================

def compute_histogram(img):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    # 0-255 arası her yoğunluk değeri için piksel say
    histogram = np.zeros(256, dtype=np.int64)
    düzleştirilmiş = gri.flatten()

    for v in range(256):
        histogram[v] = int(np.sum(düzleştirilmiş == v))

    return histogram


def histogram_stretch(img):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img).astype(float)
    else:
        gri = img.astype(float)

    minimum = gri.min()
    maksimum = gri.max()

    if maksimum == minimum:
        return gri.astype(np.uint8)

    # Doğrusal germe formülü: yeni = (eski - min) / (max - min) * 255
    gerilmis = (gri - minimum) / (maksimum - minimum) * 255.0

    return np.clip(gerilmis, 0, 255).astype(np.uint8)


# ==============================================================
# 8. ARİTMETİK İŞLEMLER
# ==============================================================

def add_images(img1, img2):
    # İki görüntüyü piksel piksel topla, 255'i geçenler 255'e sabitlenir
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])

    toplam = img1[:h, :w].astype(np.int32) + img2[:h, :w].astype(np.int32)

    return np.clip(toplam, 0, 255).astype(np.uint8)


def divide_images(img1, img2):
    # img1 / img2 bölmesi — sıfıra bölmeyi önlemek için payda 0 olanlar 1 yapılır
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])

    payda = img2[:h, :w].astype(float)
    payda[payda == 0] = 1.0

    # Sonucu görünür aralığa taşımak için 128 ile çarp
    sonuç = img1[:h, :w].astype(float) / payda * 128.0

    return np.clip(sonuç, 0, 255).astype(np.uint8)


# ==============================================================
# 9. KONTRAST ARTIRMA
# ==============================================================

def enhance_contrast(img, alfa=1.5, beta=20):
    # Doğrusal dönüşüm: çıktı = alfa * giriş + beta
    # alfa > 1 → kontrast artar, beta > 0 → parlaklık artar
    sonuç = img.astype(float) * alfa + beta
    return np.clip(sonuç, 0, 255).astype(np.uint8)


# ==============================================================
# 10. MEAN (ORTALAMA) FİLTRE — KONVOLÜSYON
# ==============================================================

def mean_filter(img, k=3):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    # k×k büyüklüğünde ortalama çekirdeği oluştur (tüm elemanlar eşit ağırlıklı)
    çekirdek = np.ones((k, k), dtype=float) / (k * k)

    return konvolüsyon_uygula(gri, çekirdek)


# ==============================================================
# 11. EŞİKLEME
# ==============================================================

def single_threshold(img, esik=128):
    # Tek küresel eşikleme
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    sonuç = np.zeros_like(gri, dtype=np.uint8)
    sonuç[gri >= esik] = 255

    return sonuç


def otsu_threshold(img):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    # Normalize edilmiş histogram hesapla
    histogram = compute_histogram(gri)
    toplam_piksel = gri.size
    p = histogram.astype(float) / toplam_piksel

    en_iyi_esik = 0
    en_iyi_varyans = 0.0

    # 0-255 arası tüm olası eşik değerlerini dene
    # Sınıflar arası varyansı maksimum yapan eşiği seç
    for t in range(1, 255):
        w0 = p[:t].sum()   # arka plan ağırlığı
        w1 = p[t:].sum()   # ön plan ağırlığı

        if w0 == 0 or w1 == 0:
            continue

        mu0 = float(np.sum(np.arange(t, dtype=float)     * p[:t])) / w0
        mu1 = float(np.sum(np.arange(t, 256, dtype=float) * p[t:])) / w1

        # Otsu'nun sınıflar arası varyans formülü
        varyans = w0 * w1 * (mu0 - mu1) ** 2

        if varyans > en_iyi_varyans:
            en_iyi_varyans = varyans
            en_iyi_esik = t

    return single_threshold(gri, en_iyi_esik), en_iyi_esik


# ==============================================================
# 12. KENAR BULMA — PREWİTT
# ==============================================================

def prewitt_edge(img):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    # Prewitt çekirdekleri
    # Kx: yatay kenarları bulur (soldan sağa geçişler)
    Kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=float)

    # Ky: dikey kenarları bulur (yukarıdan aşağıya geçişler)
    Ky = np.array([[-1, -1, -1],
                   [ 0,  0,  0],
                   [ 1,  1,  1]], dtype=float)

    # Her iki yönde konvolüsyon uygula
    Gx = konvolüsyon_uygula(gri, Kx).astype(float)
    Gy = konvolüsyon_uygula(gri, Ky).astype(float)

    # Kenar büyüklüğü: iki yönün bileşkesi
    büyüklük = np.sqrt(Gx ** 2 + Gy ** 2)

    return np.clip(büyüklük, 0, 255).astype(np.uint8)


# ==============================================================
# 13. GÜRÜLTÜ EKLEME & FİLTRELER
# ==============================================================

def add_salt_pepper(img, oran=0.02):
    gürültülü = img.copy()
    piksel_sayısı = img.shape[0] * img.shape[1]
    gürültü_sayısı = int(piksel_sayısı * oran)

    # Salt (tuz) — beyaz pikseller ekle
    satırlar = np.random.randint(0, img.shape[0], gürültü_sayısı)
    sütunlar = np.random.randint(0, img.shape[1], gürültü_sayısı)
    if len(img.shape) == 2:
        gürültülü[satırlar, sütunlar] = 255
    else:
        gürültülü[satırlar, sütunlar] = [255, 255, 255]

    # Pepper (biber) — siyah pikseller ekle
    satırlar = np.random.randint(0, img.shape[0], gürültü_sayısı)
    sütunlar = np.random.randint(0, img.shape[1], gürültü_sayısı)
    if len(img.shape) == 2:
        gürültülü[satırlar, sütunlar] = 0
    else:
        gürültülü[satırlar, sütunlar] = [0, 0, 0]

    return gürültülü


def median_filter(img, k=3):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    pad = k // 2
    doldurulmus = np.pad(gri.astype(int), pad, mode='edge')
    yükseklik, genislik = gri.shape

    # Tüm k×k pencereleri 3 boyutlu diziye topla
    pencereler = np.zeros((yükseklik, genislik, k * k), dtype=int)
    indeks = 0

    for ki in range(k):
        for kj in range(k):
            pencereler[:, :, indeks] = doldurulmus[ki:ki + yükseklik, kj:kj + genislik]
            indeks += 1

    # Her piksel için penceresindeki değerleri sırala, ortadakini al
    pencereler.sort(axis=2)
    ortanca_indeks = (k * k) // 2

    return pencereler[:, :, ortanca_indeks].astype(np.uint8)


# ==============================================================
# 14. UNSHARP MASKING (KESKİNLEŞTİRME)
# ==============================================================

def unsharp_mask(img, k=5, sigma=1.0, miktar=1.5):
    # Önce gri tona çevir
    if len(img.shape) == 3:
        gri = to_grayscale(img)
    else:
        gri = img.copy()

    # Gaussian çekirdeği formülle oluştur
    yarıçap = k // 2
    x_eksen = np.arange(-yarıçap, yarıçap + 1, dtype=float)
    xx, yy = np.meshgrid(x_eksen, x_eksen)
    çekirdek = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    çekirdek = çekirdek / çekirdek.sum()  # normalize et

    # Önce görüntüyü bulanıklaştır (Gaussian filtre)
    bulanık = konvolüsyon_uygula(gri, çekirdek).astype(float)

    # Keskinleştirme formülü: keskin = orijinal + miktar * (orijinal - bulanık)
    keskin = gri.astype(float) + miktar * (gri.astype(float) - bulanık)

    return np.clip(keskin, 0, 255).astype(np.uint8)


# ==============================================================
# 15. MORFOLOJİK İŞLEMLER
# ==============================================================

def dilate(img, k=3):
    # Genişleme: k×k pencerede maksimum değer alınır → beyaz bölgeler büyür
    if len(img.shape) == 3:
        binary = to_binary(img)
    else:
        binary = img.copy()

    pad = k // 2
    # Kenarlarda siyah dolgu (genişleme dışarı taşmasın)
    doldurulmus = np.pad(binary, pad, mode='constant', constant_values=0)
    yükseklik, genislik = binary.shape

    çıktı = np.zeros((yükseklik, genislik), dtype=np.uint8)

    # Her pencere pozisyonu için maksimum değeri al
    for ki in range(k):
        for kj in range(k):
            çıktı = np.maximum(çıktı, doldurulmus[ki:ki + yükseklik, kj:kj + genislik])

    return çıktı


def erode(img, k=3):
    # Aşınma: k×k pencerede minimum değer alınır → siyah bölgeler büyür
    if len(img.shape) == 3:
        binary = to_binary(img)
    else:
        binary = img.copy()

    pad = k // 2
    # Kenarlarda beyaz dolgu (aşınma dışarı taşmasın)
    doldurulmus = np.pad(binary, pad, mode='constant', constant_values=255)
    yükseklik, genislik = binary.shape

    çıktı = np.full((yükseklik, genislik), 255, dtype=np.uint8)

    # Her pencere pozisyonu için minimum değeri al
    for ki in range(k):
        for kj in range(k):
            çıktı = np.minimum(çıktı, doldurulmus[ki:ki + yükseklik, kj:kj + genislik])

    return çıktı


def morpho_open(img, k=3):
    # Açma = Önce Aşınma, sonra Genişleme
    # Küçük beyaz gürültüleri temizler
    return dilate(erode(img, k), k)


def morpho_close(img, k=3):
    # Kapama = Önce Genişleme, sonra Aşınma
    # Küçük siyah delikleri kapatır
    return erode(dilate(img, k), k)
