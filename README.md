# Stenoz — koronar arteriya stenozini rentgen angiografiyada aniqlash

[![CI](https://github.com/uzbtrust/stenoz/actions/workflows/ci.yml/badge.svg)](https://github.com/uzbtrust/stenoz/actions/workflows/ci.yml)

Koronar angiografiya rasmida qon tomir **torayishi (stenoz) bor yoki yo'q**ligini
aniqlaydi va **qayerda** ekanini ko'rsatadi. Ikki bosqichli tizim:

1. **AI detektor (asosiy)** — U-Net, ARCADE `stenosis` to'plamida o'qitilgan;
   stenozni to'g'ridan-to'g'ri topadi (heatmap + ishonch darajasi).
   Held-out test: rasm darajasida sensitivity **95.7%**, F1 **0.645**.
2. **Geometrik izohlash** — tomir U-Net segmentatsiyasi (test Dice 0.702) →
   markaziy chiziq (skeleton) → diametr profili → torayish darajasi (%).
   Izohlanadigan: har bir aniqlash uchun tekshirib bo'ladigan diametr grafigi.

Loyiha va uslubiyat batafsil tavsiflangan ilmiy maqolada: [report/Stenoz_Ilmiy_Maqola.pdf](report/Stenoz_Ilmiy_Maqola.pdf) ([.docx](report/Stenoz_Ilmiy_Maqola.docx)).

![To'g'ridan-to'g'ri stenoz detektori natijasi](report/figures/fig5_direct_detector.png)

## Nega ikki bosqich

ARCADE'ning `stenosis` qismida rasmlarning deyarli 100%'ida kamida bitta
belgilangan lezyon bor — amalda negativ (sog'lom) sinf yo'q. Shu sabab oddiy
rasm-darajasidagi ikkilik klassifikator o'rganish uchun kontrastga ega emas.
Loyiha buning o'rniga lokalizatsiya masalasi sifatida qurilgan: avval
izohlanadigan geometrik baholovchi (sun'iy-kiritish protokoli bilan
tekshirilgan), so'ngra bevosita stenoz belgilariga o'qitilgan U-Net detektor —
bu ikkinchisi asosiy natijani beradi, birinchisi esa uning chiqishini
izohlaydigan qatlam sifatida ishlaydi. To'liq mulohaza va tajribalar
ilmiy maqolada.

## Natijalar

| Model | Fayl | Test natijasi |
|---|---|---|
| Stenoz-detektor (asosiy) | `models/unet_stenosis.pt` | F1 0.645 · recall 95.7% · rasm-darajasidagi sensitivity 95.7% |
| Tomir segmentatsiyasi (izoh uchun) | `models/unet_vessel.pt` | Dice 0.702 |

Ikkalasi ham Kaggle GPU'da (NVIDIA Tesla T4) noldan o'qitilgan — bazaviy
konfiguratsiya `src/unet.py` (base=32, 4 bosqichli enkoder–dekoder).

## O'rnatish va ishga tushirish

Python 3.12+ kerak (`scipy==1.18.0` talabi).

```bash
git clone https://github.com/uzbtrust/stenoz.git
cd stenoz
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py   # o'qitilgan vaznlarni Hugging Face'dan oladi
streamlit run app.py                # http://localhost:8501
```

Model vaznlarisiz ham ilova ishlaydi — bu holda sidebar avtomatik
"Klassik (Frangi)" segmentatsiya usuliga o'tadi.

### GUI

- **Rentgen — namunalar** — `samples/` papkasidan tasodifiy rasm tanlanadi
  (`🎲 Tasodifiy namuna`); AI detektor stenozni topadi, yashil quti — kardiolog
  belgilagan haqiqiy lezyon (ground truth).
- **MRT — rasm yuklash** — o'z rasmingizni yuklaysiz; geometrik usul
  ishlatiladi (AI modellari faqat rentgenda o'qitilgan, quyidagi
  Cheklovlar bo'limiga qarang).
- Har ikkala rejimda "Geometrik izoh" paneli tomir skeleti va diametr
  profilini ko'rsatadi.

## Ma'lumotlar to'plami

[ARCADE](https://www.kaggle.com/datasets/nikitamanaenkov/annotated-x-ray-angiography-dataset)
(MICCAI 2023) — 1500 ta rentgen koronar angiogramma, COCO formatidagi
poligon annotatsiyalar bilan (`syntax`: tomir segmentatsiyasi, `stenosis`:
lezyon lokalizatsiyasi). Hajmi katta (~475MB) bo'lgani uchun bu repoga
kiritilmagan — yuqoridagi havoladan yuklab, `dataset/data/{syntax,stenosis}/...`
tuzilishida joylashtiring (qayta o'qitish yoki baholash skriptlarini
ishlatish uchungina kerak; `app.py`'ni ishga tushirish uchun shart emas,
chunki `samples/`da namunaviy rasmlar allaqachon bor).

## Qayta o'qitish

```bash
kaggle kernels push -p kaggle_train      --accelerator NvidiaTeslaT4   # tomir U-Net
kaggle kernels push -p kaggle_stenosis   --accelerator NvidiaTeslaT4   # stenoz-detektor
```

Ikkala kernel ham `kaggle_train/train_kernel.py` /
`kaggle_stenosis/train_stenosis_kernel.py`da, 60 epoxa, AdamW + kosinus LR
jadvali, aralash aniqlik (fp16).

## Baholash

```bash
python src/eval_stenosis_dl.py --split val --n 100        # AI detektor
python src/eval_synthetic.py   --split val --n 200        # geometrik, nazoratli (sun'iy-kiritish)
python src/eval_real.py        --split val --n 100 [--dl] # geometrik, real rasmlarda
```

Batafsil metodologiya va to'liq natijalar jadvali: [report/HISOBOT.md](report/HISOBOT.md).

## Loyiha tuzilmasi

```
app.py                       Streamlit GUI
src/dlstenosis.py            AI stenoz-detektor (inference)
src/dlseg.py                 tomir U-Net segmentatsiya (inference)
src/unet.py                  U-Net arxitektura (Kaggle kernellari bilan bir xil bo'lishi shart)
src/pipeline.py               geometrik detektor (markaziy chiziq + diametr profili)
src/segment.py                Frangi avto-segmentatsiya (vazn yo'q bo'lganda fallback)
src/synth.py                  sun'iy stenoz generatori (nazoratli tekshiruv uchun)
src/dataio.py                 ARCADE (COCO) yuklash
src/eval_*.py                 baholash skriptlari
src/train_unet.py             lokal o'qitish skripti
scripts/download_models.py    vaznlarni Hugging Face'dan olish
kaggle_train/                 tomir U-Net Kaggle kerneli
kaggle_stenosis/              stenoz-detektor Kaggle kerneli
models/                       metrikalar (vaznlar HF'da, yuqoriga qarang)
samples/                      10 ta namunaviy rasm + ground-truth annotatsiya
report/                       ilmiy maqola (PDF/DOCX), figuralar, generatsiya skriptlari
```

## Cheklovlar

- **Modallik**: barcha o'qitish/baholash ma'lumoti rentgen koronar
  angiografiya (XCA). MRT/MRA rasmlari uchun tekshirilmagan — geometrik usul
  to'g'ri tomir maskasi berilganda modallikdan mustaqil, lekin ikkala
  o'qitilgan U-Net rentgen kontrast statistikasiga moslashtirilgan.
- **Precision**: standart ishlash nuqtasida aniqlangan lezyonlarning
  taxminan yarmi haqiqiy belgi bilan ustma-ust tushmaydi (recall'ga qasddan
  ustuvorlik berilgan — pos_weight=10).
- Bu loyiha tadqiqot/namoyish maqsadida qurilgan va **klinik diagnostika
  uchun tekshirilmagan, sertifikatlanmagan yoki mo'ljallanmagan**.

To'liq tahlil: [ilmiy maqola](report/Stenoz_Ilmiy_Maqola.pdf), 6- va 7-bo'lim.

## Litsenziya

Kod — [MIT](LICENSE). ARCADE ma'lumotlar to'plami o'z original litsenziyasi
ostida (yuqoridagi havolaga qarang); ushbu litsenziya unga taalluqli emas.
