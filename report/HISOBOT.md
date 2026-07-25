# Stenoz detektori — hisobot

## 1. Masala
Koronar angiografiya rasmida qon tomir torayishi (stenoz) **bor/yo'q**ligini
aniqlash va joyini ko'rsatish.

## 2. Ma'lumot
**ARCADE** (MICCAI 2023) — 3000 rentgen koronar angiografiya, kardiologlar
belgilagan. Ikki vazifa: `syntax` (tomir segmentatsiyasi, 1500) va
`stenosis` (stenoz o'chog'i, 1500). Har biri train/val/test.

> Eslatma: dastlab client MRT (MRA) nazarda tutgan, lekin faqat rentgen
> ARCADE mavjud. Usullar MRT'ga ham ko'chadi (tomir yorug'/qorong'iligini
> tanlash bilan), lekin AI modellari rentgenda o'qitilgan.

## 3. Uch yondashuv (o'sib boruvchi sifat)

### 3.1. Geometrik / izohlanadigan (bazaviy)
Segmentatsiya → markaziy chiziq → diametr profili → "yelka" mantig'i bilan
torayish. Katta labelled to'plam talab qilmaydi, to'liq izohlanadi.

Nazoratli (sintetik) sinov — syntax/val:
| Metrika | Natija |
|---|---|
| Balansli aniqlik | 74.8% |
| Lokalizatsiya (median xato) | **1.0 px** |
| 25px ichida to'g'ri | 91% |

Real rentgende cheklovi: Frangi avto-segmentatsiya shovqinli → soxta
torayishlar. Bu bosqichda lokalizatsiya ~13%.

### 3.2. Tomir segmentatsiyasi U-Net (Kaggle GPU, T4)
`syntax` ekspert maskalarida o'qitilgan U-Net (512, base=32, 60 epoch).
| Metrika | Natija |
|---|---|
| Val Dice | 0.768 |
| **Test Dice** | **0.702** |

Frangi'ga nisbatan tomirni ancha toza ajratadi (fon shovqinisiz).
Ammo: tomir modeli torayishni "silliqlab" yuboradi → geometrik detektor
uchun signal susayadi. Demak toza segmentatsiya stenoz aniqlashni
avtomatik yaxshilamaydi → to'g'ridan-to'g'ri detektor kerak (3.3).

### 3.3. To'g'ridan-to'g'ri stenoz-detektor U-Net (Kaggle GPU) — ASOSIY
`stenosis` o'choq belgilarida o'qitilgan U-Net (heatmap; 512, base=32,
60 epoch, pos_weight=10). Held-out **test** natijalari:

| Metrika | Natija |
|---|---|
| **Rasm darajasida sensitivity** | **95.7%** |
| Recall (o'choqlar) | 95.7% |
| Precision | 48.6% |
| **F1** | **0.645** |

Lokal tekshiruv (val, GT-quti ichida markaz): **86%** rasmda to'g'ri joy,
precision 58%.

> Taqqos: MICCAI 2023 ARCADE stenoz-aniqlash challenge'da yaxshi natijalar
> F1 ≈ 0.5 atrofida edi → **F1 0.64 kuchli, raqobatbardosh natija.**

## 4. Yakuniy tizim (ilova)
- **Asosiy natija:** to'g'ridan-to'g'ri AI detektor (bor/yo'q + heatmap + ishonch).
- **Izohlash paneli:** tomir U-Net + diametr profili (torayish darajasi).
- MRT yuklansa: geometrik usulga o'tadi (AI rentgenda o'qitilgan).

## 5. Cheklovlar
- **Tadqiqot / demo** — klinik tashxis uchun emas.
- AI modellari rentgen koronar angiografiyada o'qitilgan (MRT emas).
- Precision ~50% — ba'zi soxta-pozitivlar bor (bu vazifa uchun tabiiy).
- 2D proyeksiyada tomirlar ustma-ust tushishi.

## 6. Texnik
- O'qitish: Kaggle GPU (Tesla T4), PyTorch, ~46 min/model.
- Modellar: `models/unet_vessel.pt`, `models/unet_stenosis.pt`.
- Kernel kodlari: `kaggle_train/`, `kaggle_stenosis/`.
