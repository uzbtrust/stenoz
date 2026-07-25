# Modellar

O'qitilgan vaznlar (`.pt`) hajmi katta bo'lgani uchun bu repoda emas,
Hugging Face Hub'da saqlanadi:

**https://huggingface.co/uzbtrust/stenoz-coronary-stenosis-unet**

Yuklab olish:

```bash
python scripts/download_models.py
```

Bu ikkala faylni shu papkaga joylaydi:

| Fayl | Vazifa | Test natijasi |
|---|---|---|
| `unet_stenosis.pt` | Stenozni bevosita aniqlash | F1 0.645 · sensitivity 95.7% |
| `unet_vessel.pt` | Tomir segmentatsiyasi | Dice 0.702 |

Model arxitekturasi: `src/unet.py`. Metrikalar: `metrics.json`,
`metrics_stenosis.json` (shu papkada, git bilan birga keladi).

Vaznlarsiz ham ilova ishlaydi — sidebar'da "Klassik (Frangi)" usuliga
avtomatik o'tadi (`src/dlseg.py`, `src/dlstenosis.py`dagi `available()`
tekshiruvi orqali).
