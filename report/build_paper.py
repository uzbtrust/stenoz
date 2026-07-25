"""Builds the Stenoz research paper as a polished PDF using reportlab."""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas as rl_canvas

ROOT = Path(__file__).parent.parent
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "Stenoz_Ilmiy_Maqola.pdf"

NAVY = colors.HexColor("#1a2b4c")
ACCENT = colors.HexColor("#2c5f8a")
DARK = colors.HexColor("#1e2530")
LIGHTBLUE = colors.HexColor("#eaf1f8")
GREY = colors.HexColor("#f4f4f4")

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "PaperTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=20, leading=25, textColor=NAVY, spaceAfter=6, alignment=TA_LEFT)
subtitle_style = ParagraphStyle(
    "Subtitle", parent=styles["Normal"], fontName="Helvetica-Oblique",
    fontSize=11, textColor=colors.HexColor("#555555"), spaceAfter=14)
h1 = ParagraphStyle(
    "H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15,
    textColor=NAVY, spaceBefore=18, spaceAfter=8,
    borderWidth=0, borderColor=ACCENT, borderPadding=0)
h2 = ParagraphStyle(
    "H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
    textColor=ACCENT, spaceBefore=12, spaceAfter=6)
body = ParagraphStyle(
    "Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.7,
    leading=14, alignment=TA_JUSTIFY, spaceAfter=8)
abstract_style = ParagraphStyle(
    "Abstract", parent=body, fontSize=9.3, leading=13.2, leftIndent=14,
    rightIndent=14, textColor=colors.HexColor("#222222"))
caption_style = ParagraphStyle(
    "Caption", parent=styles["Normal"], fontName="Helvetica-Oblique",
    fontSize=8.3, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#444444"),
    spaceAfter=14, spaceBefore=4)
eq_label_style = ParagraphStyle(
    "EqLabel", parent=styles["Normal"], fontName="Courier", fontSize=9.5,
    textColor=colors.white, alignment=TA_CENTER, leading=15)
refs_style = ParagraphStyle(
    "Refs", parent=styles["Normal"], fontName="Helvetica", fontSize=9,
    leading=13, spaceAfter=6, leftIndent=14, firstLineIndent=-14)
affil_style = ParagraphStyle(
    "Affil", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5,
    textColor=colors.HexColor("#333333"), spaceAfter=16)


def eq_box(latex_like_text, height=None):
    """Dark equation block, mirrors the reference paper's boxed-equation style."""
    t = Table([[Paragraph(latex_like_text, eq_label_style)]], colWidths=[6.3*inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DARK),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("BOX", (0, 0), (-1, -1), 0.5, DARK),
    ]))
    return t


def diagram_box(text):
    """Light monospace box for ASCII architecture / pipeline diagrams."""
    style = ParagraphStyle("Diagram", parent=styles["Normal"], fontName="Courier",
                           fontSize=8, leading=11, textColor=colors.HexColor("#111111"))
    lines = text.strip("\n").split("\n")
    html = "<br/>".join(l.replace(" ", "&nbsp;") for l in lines)
    t = Table([[Paragraph(html, style)]], colWidths=[6.3*inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), GREY),
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#cccccc")),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
    ]))
    return t


th_style = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold",
                          fontSize=8.7, leading=11, textColor=colors.white, alignment=TA_CENTER)
th_style_left = ParagraphStyle("THL", parent=th_style, alignment=TA_LEFT)
td_style = ParagraphStyle("TD", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=8.7, leading=11, alignment=TA_CENTER)
td_style_left = ParagraphStyle("TDL", parent=td_style, alignment=TA_LEFT)


def metric_table(header, rows, col_widths=None):
    """Table cells must be Paragraphs, not raw strings — raw strings are drawn
    literally and do not parse mini-XML markup or HTML entities."""
    data = [[Paragraph(str(h), th_style_left if i == 0 else th_style)
            for i, h in enumerate(header)]]
    for row in rows:
        data.append([Paragraph(str(c), td_style_left if i == 0 else td_style)
                    for i, c in enumerate(row)])
    t = Table(data, colWidths=col_widths, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHTBLUE]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbbbbb")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def fig(name, width=6.3*inch, caption=None):
    img_path = FIG / name
    from PIL import Image as PILImage
    w, h = PILImage.open(img_path).size
    ratio = h / w
    im = Image(str(img_path), width=width, height=width*ratio)
    items = [im]
    if caption:
        items.append(Spacer(1, 3))
        items.append(Paragraph(caption, caption_style))
    return KeepTogether(items)


def P(text):
    return Paragraph(text, body)


def H1(text):
    return Paragraph(text, h1)


def H2(text):
    return Paragraph(text, h2)


def rule():
    return HRFlowable(width="100%", thickness=0.8, color=ACCENT, spaceAfter=10, spaceBefore=2)


# ============================================================================
story = []

story.append(Paragraph(
    "Rentgen Angiografiyada Koronar Arteriya Stenozini Aniqlash uchun "
    "Gibrid Geometrik va Chuqur O'rganish Tizimi", title_style))
story.append(Paragraph(
    "Izohlanadigan diametr profilidan GPU'da o'qitilgan lezyon detektorlarigacha — ARCADE ma'lumotlar to'plami asosida",
    subtitle_style))
story.append(Paragraph(
    "Stenoz loyihasi &nbsp;|&nbsp; Koronar Angiografiya Tahlili &nbsp;|&nbsp; 2026",
    affil_style))
story.append(rule())

story.append(H2("Annotatsiya"))
story.append(Paragraph(
    "Ushbu maqolada koronar arteriya stenozini (tomir torayishini) rentgen angiografiya "
    "rasmlarida aniqlovchi ikki bosqichli tizim taqdim etiladi. Loyiha kichik klinik AI "
    "loyihalari uchun odatiy bo'lgan real cheklov ostida ishlab chiqildi: mavjud belgilangan "
    "ma'lumotlar to'plami mijoz dastlab so'ragan tasvirlash usuliga (magnit-rezonans "
    "angiografiya, MRT) mos kelmadi, va rasm darajasida deyarli hech qanday sog'lom (negativ) "
    "namuna mavjud emas edi. Bunday ma'lumotga mos kelmaydigan ikkilik (binary) klassifikatorni "
    "majburan qo'llash o'rniga, biz to'liq izohlanadigan geometrik bazaviy usul — tomir "
    "segmentatsiyasi, markaziy chiziqni ajratib olish va har bir tomir uchun ikki tomonlama "
    "\"yelka\" (shoulder) mos yozuv qoidasi bilan diametr profilini o'lchash — ishlab chiqdik, "
    "va uni stenoz joyi hamda darajasi haqida aniq ma'lumot beradigan sun'iy-kiritish (synthetic-"
    "injection) protokoli orqali tekshirdik. So'ngra ochiq ARCADE koronar angiografiya "
    "to'plamidan (MICCAI 2023) foydalanib, Kaggle GPU infratuzilmasida (NVIDIA Tesla T4) ikkita "
    "konvolyutsion enkoder&ndash;dekoder (U-Net) modelini o'qitdik: tomir segmentatsiyasi tarmog'i "
    "(test Dice 0.702) va, asosiy natijamiz sifatida, bevosita stenoz belgilariga o'qitilgan "
    "lezyon detektori. To'g'ridan-to'g'ri detektor held-out test to'plamida F1=0.645, recall "
    "95.7% va rasm darajasidagi sezuvchanlik 95.7% ko'rsatkichlariga erishdi &mdash; bu klassik "
    "Frangi filtriga asoslangan bazaviy usuldan sezilarli yaxshi natija: o'sha usul stenozni "
    "faqat 13% rasmda to'g'ri joylashtirgan bo'lsa, o'qitilgan detektor xuddi shu tekshiruv "
    "to'plamida 86% ni tashkil etdi. Biz ushbu progressiyani, jumladan bitta manfiy (negative) "
    "natijani ham (tomir segmentatsiyasi sifatini oshirish lokalizatsiyani yaxshilamadi, chunki "
    "u aynan biz aniqlamoqchi bo'lgan torayishni silliqlab yuboradi) — vazifaga xos nazorat "
    "(supervision) ikki bosqichli \"segmentatsiya keyin o'lchash\" pipeline'idan nega ustun "
    "kelishining dalili sifatida keltiramiz. Tizim o'qitilgan detektorni geometrik profilovchi "
    "bilan birlashtirib, inson o'qiy oladigan izoh qatlami sifatida Streamlit ilovasida joriy "
    "qilingan.", abstract_style))
story.append(Spacer(1, 6))
story.append(rule())

# --------------------------------------------------------------------------
story.append(H1("1. Kirish"))
story.append(P(
    "Koronar arteriya kasalligi odatda invaziv rentgen koronar angiografiya (XCA) usuli bilan "
    "baholanadi: koronar arteriyalarga rentgen nurini yutuvchi kontrast modda yuboriladi va "
    "fluoroskopiya ostida tasvirga olinadi. Stenoz — odatda ateroskleroz plaqasi sabab bo'ladigan, "
    "tomir bo'shlig'ining fokal torayishi bo'lib, uning darajasi sog'lom referens qismga nisbatan "
    "diametrning necha foizga kamayganligi bilan baholanadi. Angiografik kadrlardan stenozni "
    "avtomatik aniqlash klinisyenlar uchun ikkinchi ko'rib chiquvchi vosita, shuningdek tadqiqot "
    "va o'quv quroli sifatida ham qimmatlidir."))
story.append(P(
    "Ushbu loyiha client'ning <b>magnit-rezonans angiografiya (MRT/MRA)</b> rasmlarida stenoz "
    "borligini klassifikatsiya qilish so'rovidan boshlangan edi. Biroq, client taqdim eta olgan "
    "yagona ma'lumotlar to'plami <b>ARCADE</b> (Automatic Region-based Coronary Artery Disease "
    "diagnostics using X-ray Angiography) bo'lib chiqdi — bu kardiologlar tomonidan belgilangan, "
    "ochiq, ammo MRT'dan butunlay boshqa tasvirlash usuli bo'lgan rentgen koronar angiogrammalar "
    "to'plami; client MRT ma'lumotini boshqa manbadan olish imkoniga ega emas edi. Buni "
    "to'xtatuvchi muammo sifatida ko'rish o'rniga, biz modallik nomuvofiqligini ochiq, hujjatlashtirilgan "
    "cheklov (7-bo'lim) sifatida qabul qilib, mavjud ma'lumot ustida eng kuchli tizimni qurdik — "
    "va usulni shunday loyihaladikki, u faqat bitta segmentatsiya parametrini (tomir "
    "qutbliligini) o'zgartirish orqali MRT'ga ham ko'chadi."))
story.append(P(
    "Ikkinchi, ancha nozik ma'lumot muammosi butun yondashuvimizni belgiladi: ARCADE'ning stenoz "
    "qismida <b>1000 tadan 997 tasi</b> o'qitish rasmida, va val/test rasmlarining <b>100%</b>ida "
    "kamida bitta belgilangan stenoz namunasi bor. Rasm darajasida amalda negativ (sog'lom) sinf "
    "umuman yo'q. Bunday ma'lumotda o'qitilgan oddiy ikkilik klassifikator deyarli hech narsa "
    "o'rgana olmaydi, chunki sinflar orasida o'rganish uchun kontrast yo'q — bu to'plam <i>rasm "
    "darajasidagi klassifikatsiya</i> uchun emas, balki <i>lezyonni joylashtirish (localization)</i> "
    "uchun mo'ljallangan. Aynan shu kuzatuv butun metodologik yo'nalishimizni belgiladi, bu "
    "keyingi bo'limlarda tavsiflanadi."))
story.append(P(
    "<b>Hissa.</b> (1) Tomir diametri profiliga asoslangan, ikki tomonlama \"yelka\" mos yozuv "
    "qoidasi bilan ishlaydigan, izohlanadigan va oz ma'lumot talab qiladigan geometrik stenoz "
    "baholovchisi, hamda nazoratli tekshiruv uchun aniq haqiqiy ma'lumot beruvchi sun'iy-kiritish "
    "baholash protokoli. (2) GPU infratuzilmasida noldan o'qitilgan ikkita U-Net modeli: (a) tomir "
    "segmentatsiyasi va (b) bevosita stenoz-hudud aniqlash, to'liq tajribaviy solishtiruv bilan. "
    "(3) Hujjatlashtirilgan manfiy natija: tomir-segmentatsiyasi sifatini oshirish keyingi stenoz "
    "lokalizatsiyasini yaxshilamaydi, chunki aniq segmentatsiya geometrik usul tayanadigan torayish "
    "signalini qisman o'chirib yuboradigan silliq tomir siluetini qayta tiklaydi. (4) Eng yaxshi "
    "natija bergan detektorni izohlanadigan profilovchi bilan izoh qatlami sifatida birlashtirgan, "
    "joriy qilingan interaktiv tizim."))

story.append(H1("2. Tegishli Ishlar"))
story.append(P(
    "<b>Koronar stenoz ma'lumotlar to'plamlari.</b> ARCADE (Popov va boshq., 2023) MICCAI 2023 "
    "musobaqasida taqdim etilgan bo'lib, Qozog'iston Respublikasi Almati shahridagi Kardiologiya "
    "va Ichki Kasalliklar Ilmiy-Tadqiqot Institutidan 3000 ta XCA kadrini (512&times;512) taqdim "
    "etadi. To'plam ikkiga bo'lingan: tomir segmentatsiyasi vazifasi (<i>syntax</i>, SYNTAX-ball "
    "usulida 25 ta nomlangan koronar segmentni anatomik belgilash) va stenoz-lokalizatsiya "
    "vazifasi (<i>stenosis</i>), har biri COCO instance-segmentation formatida 1500 tadan "
    "ekspert-belgilangan rasmga ega."))
story.append(P(
    "<b>Tomir segmentatsiyasi.</b> Frangi va boshq. (1998) ko'p-masshtabli Hessian-asosidagi "
    "\"vesselness\" filtrlashni taqdim etdi — bu klassik, o'qitishni talab qilmaydigan usul hozirgacha "
    "naycha-shakldagi tuzilmalarni kuchaytirish uchun tez bazaviy vosita sifatida keng qo'llaniladi. "
    "U-Net enkoder&ndash;dekoder arxitekturasiga (Ronneberger va boshq., 2015) asoslangan o'rganilgan "
    "alternativalar, ARCADE'ning <i>syntax</i> qismi taqdim etadigan miqdordagi piksel darajasidagi "
    "nazorat mavjud bo'lganda, biomedikal tasvir segmentatsiyasi uchun standart holga kelgan."))
story.append(P(
    "<b>Stenozni aniqlash.</b> XCA stenozini aniqlash bo'yicha oldingi ishlar ARCADE'dan olingan "
    "bo'linmalarda baholangan obyekt-aniqlash va segmentatsiya yondashuvlarini o'z ichiga oladi, "
    "odatda held-out test qismida F1 &asymp; 0.4&ndash;0.55 oralig'ida — bu ham vazifaning "
    "murakkabligini, ham \"haqiqiy pozitiv\" nimani anglatishi haqidagi tabiiy noaniqlikni "
    "(bitta-piksel ustma-ustlik, markaz-quti ichida, yoki IoU chegarasi) aks ettiradi. Biz "
    "markazning chegaralovchi quti ichida bo'lishi mezonini qabul qildik — bu klinik o'quvchining "
    "\"tizim to'g'ri lezyonga ko'rsatdi\" degan bahosiga mos keladi."))

story.append(H1("3. Ma'lumotlar To'plami"))
story.append(P(
    "Biz ARCADE to'plamini uning original COCO uslubidagi tuzilishida ishlatamiz: <font face='Courier'>"
    "data/&lt;task&gt;/&lt;split&gt;/images/*.png</font> va mos <font face='Courier'>annotations/</font> "
    "papkasida poligon/bbox annotatsiyalari bo'lgan COCO JSON fayli, bunda <font face='Courier'>task &isin; "
    "{syntax, stenosis}</font> va <font face='Courier'>split &isin; {train, val, test}</font>."))
story.append(metric_table(
    ["Xususiyat", "syntax vazifasi", "stenosis vazifasi"],
    [["Maqsad", "26-sinfli tomir segment segmentatsiyasi", "Stenoz (lezyon) lokalizatsiyasi"],
     ["Rasmlar (train/val/test)", "1000 / 200 / 300", "1000 / 200 / 300"],
     ["Annotatsiyalar (train)", "4,976 poligon", "1,625 poligon"],
     ["Kamida 1 pozitivli rasmlar (train)", "yo'q (to'liq tomir belgilari)", "997 / 1000 (99.7%)"],
     ["Kamida 1 pozitivli rasmlar (val, test)", "yo'q", "100% / 100%"],
     ["O'lcham", "512 &times; 512", "512 &times; 512"],
     ["Manba", "Philips Azurion 3 / Siemens Artis Zee angiograflari, Almati, Qozog'iston", ""]],
    col_widths=[1.9*inch, 2.4*inch, 2*inch]))
story.append(Spacer(1, 4))
story.append(P(
    "<i>stenosis</i> qismidagi deyarli to'liq pozitiv nisbat (yuqoridagi oxirgi ikki qator) — 1-bo'limda "
    "muhokama qilingan asosiy ma'lumot cheklovi: bu standart rasm-darajasidagi ikkilik "
    "klassifikatsiyani istisno qiladi va biz baholaydigan har bir usul uchun lokalizatsiya-birinchi "
    "yondashuvni talab qiladi."))
story.append(fig("fig1_dataset_samples.png",
                 caption="1-rasm. Kardiolog tomonidan belgilangan haqiqiy lezyon qutilari (yashil) bilan "
                         "ARCADE stenosis-vazifasi kadrlarining namunalari."))

story.append(PageBreak())
story.append(H1("4. Metodologiya"))
story.append(P(
    "Biz izchil ravishda ishlab chiqilgan tartibda uchta yondashuvni tavsiflaymiz: (A) geometrik, "
    "izohlanadigan diametr-profillash usuli; (B) o'sha geometrik profilovchini oziqlantiruvchi "
    "o'rganilgan tomir-segmentatsiya tarmog'i; va (C) bevosita stenoz belgilariga o'qitilgan U-Net. "
    "Barcha neyron modellar bitta arxitekturaga ega (4.5-bo'lim) va Kaggle'ning bepul GPU "
    "darajasida (NVIDIA Tesla T4, 512&times;512 o'lcham) o'qitilgan."))

story.append(H2("4.1 A Yondashuv &mdash; Geometrik Diametr Profillash"))
story.append(P(
    "Binary tomir maskasi berilganda (haqiqiy belgidan yoki segmentatsiya modelidan), biz: "
    "(1) morfologik skeletonizatsiya orqali medial o'qni ajratamiz; (2) maskaning Evklid masofa "
    "transformatsiyasini hisoblab, har bir skeleton pikselida lokal tomir radiusini olamiz; "
    "(3) skeletni alohida tomir yo'llariga ajratib, har bir yo'l bo'ylab 1 o'lchamli radius profili "
    "r(s) ni o'qiymiz; (4) har bir s pozitsiyasida, ikkala tomondan g oralig'i bilan siljitilgan w "
    "kenglikdagi harakatlanuvchi oyna yordamida <i>ikki tomonlama \"yelka\" mos yozuv radiusi</i>ni "
    "hisoblaymiz:"))
story.append(eq_box(
    "ref(s) = min( max<sub>&nbsp;</sub> r[s-g-w : s-g],&nbsp;&nbsp; max r[s+g+1 : s+g+w+1] )"))
story.append(P(
    "Bu nomzod lezyonning <i>ikkala</i> tomonida ham sog'lom ko'rinishdagi tomir segmenti bo'lishini "
    "talab qiladi — aynan shu narsa tomirning distal uchidagi tabiiy torayishni xato ravishda stenoz "
    "deb belgilashning oldini oladi. Lokal foizli torayish keyin quyidagicha hisoblanadi:"))
story.append(eq_box("pct(s) = ( 1 &minus; r(s) / ref(s) ) &times; 100"))
story.append(P(
    "Pozitsiya <i>pct(s)</i> klinik chegaradan (standart holatda 50%, odatiy angiografik "
    "ahamiyatlilik mezoniga mos) oshganda lezyon nomzodi sifatida belgilanadi, va belgilangan "
    "pozitsiyalarning bog'langan ketma-ketliklari o'zining maksimal torayish nuqtasida yagona "
    "lezyon sifatida birlashtiriladi. Rasm darajasidagi qaror: agar biror tomir yo'lida belgilangan "
    "lezyon bo'lsa, stenoz mavjud."))
story.append(fig("fig2_geometric_pipeline.png",
                 caption="2-rasm. Geometrik pipeline: (a) asl angiogramma, (b) ekspert tomir maskasi, "
                         "(c) diametr profillash uchun ishlatilgan ajratilgan medial-o'q skeleti."))

story.append(H2("4.2 Sun'iy-Kiritish Tekshiruv Protokoli"))
story.append(P(
    "Klinik torayish foizi uzluksiz haqiqiy signal sifatida kamdan-kam mavjud bo'lgani uchun, biz "
    "nazoratli tekshiruv protokolini qurdik: ekspert tomir maskasi berilganda, tomirni o'zining "
    "skeleti atrofida, har nuqtada o'zining o'lchangan radiusi bilan disklar birlashmasi sifatida "
    "qayta tiklaymiz (yo'qotishsiz o'z-o'zini qayta tiklash), so'ngra pozitiv sinf uchun, tasodifiy "
    "tanlangan bitta yo'lning qisqa segmentida tasodifiy tanlangan darajada (55&ndash;85%) silliq "
    "(ko'tarilgan-kosinus) radius kamayishini qo'llaymiz. Bu aniq ma'lum lezyon joyi va darajasi "
    "bilan juftlashgan negativ/pozitiv rasmlarni beradi, bu esa spetsifiklik, daraja bo'yicha "
    "sezuvchanlik va pikselda lokalizatsiya xatosini — har qanday segmentatsiya-sifati "
    "chalkashligidan mustaqil holda — o'lchash imkonini beradi."))
story.append(fig("fig3_synthetic_validation.png",
                 caption="3-rasm. Sun'iy-kiritish tekshiruvi: toza o'z-o'zini qayta tiklash (chapda) hech qanday "
                         "aniqlash bermaydi; xuddi shu tomirda sun'iy kiritilgan 63% torayish (o'ngda, yashil "
                         "xoch = kiritilgan haqiqiy belgi) to'g'ri joylashtirilgan (qizil doira)."))

story.append(H2("4.3 B Yondashuv &mdash; O'rganilgan Tomir Segmentatsiyasi"))
story.append(P(
    "Biz U-Net'ni (4.5-bo'lim) <i>syntax</i> qismining ekspert tomir-segment poligonlarida "
    "(barcha 25 anatomik toifa bitta old plan sinfiga birlashtirilgan) o'qitdik, klassik Frangi "
    "filtriga qaraganda toza, kamroq shovqinli tomir maskasi keyingi geometrik stenoz "
    "lokalizatsiyasini yaxshilaydi degan farazdan kelib chiqib. Model held-out test to'plamida "
    "<b>0.702</b> Dice ko'rsatkichiga erishdi (val: 0.768), Frangi filtrlashiga qaraganda ko'zga "
    "ko'rinarli darajada toza, fonsiz tomir maskalarini hosil qildi (4-rasm). Farazimizga qarama-qarshi "
    "o'laroq, bu toza maskalarni A-Yondashuv profilovchisiga uzatish real-rasm lokalizatsiyasini "
    "<i>yaxshilamadi</i> (5-bo'lim, 3-jadval) — buning sababini 6-bo'limda muhokama qilamiz."))
story.append(fig("fig4_frangi_vs_unet.png",
                 caption="4-rasm. Segmentatsiya sifatini solishtirish. Klassik Frangi vesselness filtrlash "
                         "(markazda) sezilarli fon shovqinini ham ushlaydi; o'qitilgan U-Net (o'ngda) asosiy "
                         "koronar tomirni toza ajratadi, ammo bu yaxshiroq lezyon lokalizatsiyasiga olib "
                         "kelmaydi (3-jadvalga qarang)."))

story.append(H2("4.4 C Yondashuv &mdash; To'g'ridan-to'g'ri Stenoz Aniqlash (Asosiy Model)"))
story.append(P(
    "Yuqoridagi manfiy natijadan kelib chiqib, biz xuddi shu U-Net arxitekturasini bevosita "
    "<i>stenosis</i> qismining lezyon poligonlarida (optimizatsiyani osonlashtirish uchun 3 px'ga "
    "kengaytirilgan) o'qitdik, vazifani \"bu piksel tomirning qismimi\" emas, balki \"bu piksel "
    "stenotik lezyonning qismimi\" degan zich ikkilik segmentatsiya sifatida shakllantirdik. Har "
    "bir kadrda pozitiv piksellar kam bo'lgani uchun, biz vaznlangan binary cross-entropy'ni "
    "(pos_weight = 10) yumshoq Dice yo'qotish funksiyasi bilan birga ishlatamiz:"))
story.append(eq_box(
    "L = BCE<sub>w=10</sub>(&sigma;(z), y) &nbsp;+&nbsp; [ 1 &minus; (2&middot;&Sigma;&sigma;(z)&middot;y + 1) / "
    "(&Sigma;&sigma;(z) + &Sigma;y + 1) ]"))
story.append(P(
    "Xulosa chiqarish vaqtida, bashorat qilingan ehtimollik xaritasi chegaralanadi (standart 0.5), "
    "minimal maydondan kichik bog'langan komponentlar tashlab yuboriladi, va har bir qolgan "
    "komponent o'zining eng yuqori ehtimolligiga teng ishonch bilan bitta aniqlangan lezyon "
    "sifatida hisobga olinadi. Aynan shu ehtimollik xaritasi, issiqlik xaritasi (heat map) sifatida "
    "chizilib, foydalanuvchiga ko'rsatiladigan asosiy vizual izoh hamdir (5-rasm)."))
story.append(diagram_box(
    "512x512 kulrang kadr\n"
    "        |\n"
    "        v\n"
    "  U-Net (enkoder-dekoder, base=32, 4 pastga-namunalash bosqichi)\n"
    "        |\n"
    "        v\n"
    "  har piksel uchun stenoz ehtimollik xaritasi  P in [0,1]^(512x512)\n"
    "        |\n"
    "        v\n"
    "  chegaralash (0.5) -> bog'langan komponentlar -> min-maydon filtri\n"
    "        |\n"
    "        v\n"
    "  aniqlanganlar: [(qator, ustun, ishonch, maydon), ...]\n"
    "        |\n"
    "        v\n"
    "  rasm qarori:  STENOZ BOR  agar  >=1 aniqlash bo'lsa"))
story.append(Spacer(1, 6))

story.append(H2("4.5 Umumiy Tarmoq Arxitekturasi va O'qitish Konfiguratsiyasi"))
story.append(P(
    "B-Yondashuv va C-Yondashuv modellari bir xil enkoder&ndash;dekoder U-Net'dan foydalanadi (base "
    "kengligi 32, to'rtta pastga/yuqoriga-namunalash bosqichi, qo'sh 3&times;3 konvolyutsiya + batch "
    "normalizatsiya + ReLU bloklari, skip-ulanishlar bilan transpozitsiyalangan-konvolyutsiya "
    "yuqoriga-namunalash, bitta-kanalli 512&times;512 kulrang kirish), shunday qilib ikki tajriba "
    "orasidagi yagona farq o'qitish maqsadi (target) bo'lib qoladi."))
story.append(metric_table(
    ["Giperparametr", "Qiymat"],
    [["Kirish o'lchami", "512 &times; 512, bitta kanal"],
     ["Base kanal kengligi", "32 (enkoder bosqichlari: 32/64/128/256/512)"],
     ["Optimizator", "AdamW, weight decay 1e-4"],
     ["LR jadvali", "Kosinus annealing, boshlang'ich LR 1.5e-3"],
     ["Yo'qotish (loss)", "BCE (+ pos_weight = 10, C-Yondashuv uchun) + yumshoq Dice"],
     ["Epoxalar / batch hajmi", "60 / 8"],
     ["Aniqlik", "Aralash aniqlik (fp16, GradScaler)"],
     ["Augmentatsiya", "Tasodifiy aylantirish, 90&deg; burish, yorqinlik o'zgarishi"],
     ["Uskuna", "Kaggle Notebooks, 1&times; NVIDIA Tesla T4 (16 GB)"],
     ["O'qitish vaqti", "&asymp; 46 s / epoxa (&asymp; 46 daqiqa har model uchun jami)"]],
    col_widths=[2.3*inch, 4*inch]))

story.append(PageBreak())
story.append(H1("5. Tajribalar va Natijalar"))
story.append(P(
    "Biz uchta baholashni keltiramiz: (i) haqiqiy belgi aniq bo'lgan sun'iy-kiritish tekshiruvi "
    "ostidagi geometrik usul; (ii) xuddi shu geometrik profilovchini oziqlantiruvchi klassik va "
    "o'rganilgan segmentatsiya old qismlarining real-rasm solishtiruvi; va (iii) asosiy natijamiz — "
    "to'g'ridan-to'g'ri detektorning held-out test ko'rsatkichi."))

story.append(H2("5.1 Geometrik Usul &mdash; Sun'iy-Kiritish Tekshiruvi"))
story.append(P(
    "<i>syntax</i> validatsiya qismidan olingan 200 juftlashgan negativ/pozitiv namunada "
    "(4.2-bo'lim protokoli), 25-pikselli lokalizatsiya tolerantligi bilan baholangan."))
story.append(metric_table(
    ["Ko'rsatkich", "Natija"],
    [["Spetsifiklik (toza &rarr; to'g'ri \"stenoz yo'q\")", "88.0%"],
     ["Sezuvchanlik (kiritilgan &rarr; to'g'ri \"stenoz\")", "61.5%"],
     ["Balansli aniqlik", "74.8%"],
     ["Lokalizatsiya xatosi (median), aniqlangan lezyonlar", "1.0 px"],
     ["Kiritilgan haqiqiy belgidan 25 px ichida joylashgan", "91%"],
     ["Sezuvchanlik, 55&ndash;65% kiritilgan torayish", "56%"],
     ["Sezuvchanlik, 65&ndash;75% kiritilgan torayish", "58%"],
     ["Sezuvchanlik, 75&ndash;85% kiritilgan torayish", "71%"]],
    col_widths=[4.3*inch, 2*inch]))
story.append(Spacer(1, 4))
story.append(P(
    "Usul signal berganda juda aniq (sub-pikselli median lokalizatsiya xatosi) va kiritilgan "
    "torayish darajasi oshgani sari sezuvchanroq bo'lib boradi — bu chegara-asosidagi geometrik "
    "qoida uchun kutilgan xatti-harakat, va ikki tomonlama \"yelka\" mantig'i to'g'ri miqdorni "
    "o'lchayotganining foydali tasdig'i."))

story.append(H2("5.2 Real Rentgen Rasmlari &mdash; Klassik va O'rganilgan Segmentatsiya Old Qismi"))
story.append(P(
    "100 ta real <i>stenosis</i>-vazifasi validatsiya rasmida (barchasi &ge;1 haqiqiy lezyonga ega) "
    "baholangan, geometrik profilovchini (i) klassik Frangi vesselness segmentatsiyasi va "
    "(ii) B-Yondashuv U-Net segmentatsiyasi bilan oziqlantirib solishtirilgan."))
story.append(metric_table(
    ["Ko'rsatkich (real rasmlar, n=100)", "Frangi + geometrik", "U-Net(tomir) + geometrik"],
    [["Rasm \"stenoz bor\" deb belgilangan", "69.0%", "33.0%"],
     ["Lezyon haqiqiy quti ichida joylashgan", "13.0%", "8.0%"],
     ["Haqiqiy qutiga tushgan aniqlashlar precisioni", "18.8%", "24.2%"],
     ["Rasm boshiga o'rtacha aniqlashlar", "1.6", "0.5"]],
    col_widths=[3.3*inch, 1.6*inch, 1.9*inch]))
story.append(Spacer(1, 4))
story.append(P(
    "Toza segmentatsiya (yuqoriroq Dice) stenoz lokalizatsiyasini yaxshi<i>lamadi</i>; sezuvchanlik "
    "ham, lokalizatsiya ham pasaydi. Biz bu qarama-qarshi natijani 6-bo'limda tahlil qilamiz."))

story.append(H2("5.3 To'g'ridan-to'g'ri Stenoz Detektori &mdash; Asosiy Natija"))
story.append(P(
    "Bevosita stenoz belgilariga o'qitilgan C-Yondashuv detektori, ARCADE'ning to'liq held-out "
    "<i>stenosis</i> test qismida (300 rasm, o'qitish yoki model tanlash jarayonida hech qachon "
    "ko'rilmagan) aniqlash-darajasidagi mezon (bashorat qilingan lezyon haqiqiy lezyon maskasi "
    "bilan ustma-ust tushsa haqiqiy pozitiv hisoblanadi) va rasm-darajasidagi mezon (rasmda "
    "&ge;1 to'g'ri joylashtirilgan aniqlash bormi) yordamida baholangan."))
story.append(metric_table(
    ["Ko'rsatkich (held-out test, n=300 rasm / 375 haqiqiy lezyon)", "Natija"],
    [["Recall (lezyon-darajasida)", "95.7%"],
     ["Precision (lezyon-darajasida)", "48.6%"],
     ["<b>F1 (lezyon-darajasida)</b>", "<b>0.645</b>"],
     ["<b>Rasm-darajasidagi sezuvchanlik</b>", "<b>95.7%</b>"],
     ["Tomir-segmentatsiya modeli (B-Yondashuv), test Dice", "0.702"]],
    col_widths=[4.8*inch, 1.5*inch]))
story.append(Spacer(1, 4))
story.append(P(
    "Alohida lokal validatsiya qayta tekshiruvida (100 rasm, 6 px tolerantlik bilan markaz-haqiqiy-"
    "quti-ichida mezoni), rasm-darajasidagi lokalizatsiya 86.0% va aniqlash-darajasidagi precision "
    "57.9% ni tashkil etdi — bu yuqoridagi held-out test raqamlariga mos keladi."))
story.append(fig("fig5_direct_detector.png",
                 caption="5-rasm. To'g'ridan-to'g'ri stenoz detektorining natijasi. Issiqlik xaritasi = "
                         "bashorat qilingan lezyon ehtimolligi; qizil doiralar = ishonch darajasi bilan "
                         "aniqlangan lezyon markazlari; yashil qutilar = kardiolog belgilagan haqiqiy stenoz. "
                         "Yuqori ishonchli aniqlashlar (0.85–1.00) doimiy ravishda belgilangan lezyon bilan mos "
                         "tushadi."))

story.append(H2("5.4 Oldin / Keyin Xulosasi"))
story.append(P(
    "Quyidagi jadval eng qaror-ahamiyatli raqamni — tizim haqiqiy lezyon joyiga qanchalik tez-tez "
    "to'g'ri ko'rsatishini — butun usul progressiyasi bo'yicha, boshqacha ko'rsatilmagan bo'lsa, "
    "bir xil 100-rasmli real-ma'lumot validatsiya to'plamida (5.2-bo'lim) o'lchangan holda ajratib "
    "ko'rsatadi."))
story.append(metric_table(
    ["Usul", "Lokalizatsiya aniqligi", "Izoh"],
    [["Klassik Frangi + geometrik profilovchi", "13%", "bazaviy"],
     ["O'rganilgan tomir-segmentatsiya U-Net + geometrik profilovchi", "8%", "toza maska, lekin signal yo'qolgan"],
     ["To'g'ridan-to'g'ri stenoz-aniqlash U-Net (asosiy model)", "86% (val) / 95.7% (test, rasm-darajasida)",
      "bazaviydan +73 foiz punkti"]],
    col_widths=[3.3*inch, 2*inch, 1.8*inch]))

story.append(H2("5.5 Izohlanuvchanlik Qatlami"))
story.append(P(
    "Qaysi detektor ishlatilishidan qat'i nazar, geometrik profilovchi (4.1-bo'lim) detektorning "
    "o'z segmentatsiyasida ishga tushirilib, biror belgilangan tomir uchun inson o'qiy oladigan "
    "diametr grafigini hosil qilishi mumkin — bu o'lchangan lokal diametrni uning ikki tomonlama "
    "\"yelka\" mos yozuviga va torayish foiziga qarshi ko'rsatib, har bir signal uchun xom ishonch "
    "ko'rsatkichidan tashqari klinisyen tushunadigan asoslashni beradi."))
story.append(fig("fig6_diameter_profile.png", width=4.6*inch,
                 caption="6-rasm. Aniqlangan lezyon uchun diametr-profili izohi: tomir bo'ylab o'lchangan "
                         "lokal diametr (ko'k) ikki tomonlama \"yelka\" mos yozuviga (chiziqli) nisbatan; "
                         "soyalangan hudud lokal torayish 50% klinik chegaradan oshgan joyni belgilaydi."))

story.append(PageBreak())
story.append(H1("6. Muhokama"))
story.append(P(
    "<b>Nega yaxshiroq segmentatsiya yordam bermaydi?</b> B-Yondashuv U-Net'i ekspert <i>tomir</i> "
    "maskasini qayta ishlab chiqarishga o'qitilgan, ARCADE'dagi ekspert tomir maskalari esa "
    "piksel-aniqligidagi lumen chegaralari emas, balki silliq anatomik konturlar sifatida "
    "chizilgan. Umumiy Dice ustma-ustligi uchun optimallashtirilgan segmentatsiya tarmog'i "
    "vizual jihatdan ishonarli, silliq tomir siluetini ishlab chiqargani uchun mukofotlanadi — "
    "bu esa butun signali o'sha siluet kengligidagi <i>lokal pasayish</i> bo'lgan texnika uchun "
    "aynan muvaffaqiyatsizlik holatidir. Aslida, B-Yondashuv A-Yondashuv tayanadigan xususiyatni "
    "\"optimallashtirib yo'qotadi\". C-Yondashuv esa torayishni alohida optimallashtirilgan yuqori "
    "oqim vazifasining hosila miqdori sifatida emas, balki bevosita nazoratlanadigan maqsad "
    "sifatida o'rganish orqali bu muammoni chetlab o'tadi."))
story.append(P(
    "<b>Precision va recall muvozanati.</b> To'g'ridan-to'g'ri detektorning held-out precisioni "
    "(48.6%) unchalik yuqori emas; belgilangan lezyonlarning taxminan yarmi haqiqiy belgi bilan "
    "ustma-ust tushmaydi. Haqiqiy stenozni o'tkazib yuborish va zararsiz segmentni ortiqcha "
    "belgilash orasidagi klinik xarajat assimetriyasini hisobga olib, biz pos_weight=10 yo'qotish "
    "hadi orqali ataylab recall'ni (95.7%) ustun qo'yamiz — bu avtonom diagnostik emas, balki "
    "ikkinchi-ko'ruvchi / triage foydalanish holatiga mos keladi. Ishonch chegarasi joriy qilingan "
    "ilovada foydalanuvchi sozlashi mumkin bo'lgan parametr sifatida ochiq qo'yilgan, bu "
    "precision/recall muvozanatini ko'ruvchining afzalligiga moslashtirish imkonini beradi."))
story.append(P(
    "<b>Izohlanadigan qatlamning qiymati.</b> To'g'ridan-to'g'ri detektor kuchliroq lokalizator "
    "bo'lgan holatlarda ham, geometrik diametr-profillash usuli <i>izoh</i> qatlami sifatida "
    "foydali bo'lib qoladi: u black-box ehtimollik xaritasini tekshirilishi mumkin bo'lgan "
    "hosila bilan fizik jihatdan mazmunli miqdorga (lumen torayish foizi) aylantiradi, va joriy "
    "qilingan tizim buni har bir aniqlash yonida ko'rsatadi."))

story.append(H1("7. Cheklovlar"))
story.append(Paragraph(
    "&bull; <b>Modallik nomuvofiqligi.</b> Barcha o'qitish va baholash ma'lumotlari rentgen koronar "
    "angiografiya; ushbu tadqiqot uchun MRT (MRA) rasmlari mavjud emas edi. Geometrik usul "
    "(4.1-bo'lim) to'g'ri tomir maskasi berilganda modallikdan mustaqil (faqat segmentatsiya old "
    "qismining qutblilik farazini o'zgartirish kerak), ammo ikkita o'qitilgan U-Net modeli "
    "(4.3&ndash;4.4-bo'limlar) rentgen kontrast statistikasiga moslashtirilgan va MRT'da "
    "tekshirilmagan.<br/>"
    "&bull; <b>Precision.</b> Standart ishlash chegarasida, qat'iy ustma-ustlik mezoni bo'yicha "
    "aniqlashlarning taxminan yarmi soxta-pozitiv; ba'zilari haqiqiy lezyonga yaqin, aloqasiz "
    "xatolar emas.<br/>"
    "&bull; <b>2D proyeksiya.</b> XCA 3D tomir tizimining 2D proyeksiyasi; tomirlarning ustma-ust "
    "tushishi/qisqarishi haqiqiy stenozdan mustaqil ravishda ko'rinadigan diametrni buzishi "
    "mumkin.<br/>"
    "&bull; <b>Tadqiqot/namoyish holati.</b> Ushbu tizim amaliy tadqiqot mashqi sifatida qurilgan "
    "va aniq ravishda klinik diagnostika uchun tekshirilmagan, sertifikatlanmagan yoki "
    "mo'ljallanmagan.",
    body))

story.append(H1("8. Xulosa va Kelgusi Ishlar"))
story.append(P(
    "Biz real ma'lumot cheklovlari ostida (noto'g'ri modallik mavjudligi, deyarli mavjud bo'lmagan "
    "negativ sinf) koronar stenoz detektorlarining uch bosqichli progressiyasini qurdik va "
    "baholadik, natijada bevosita nazoratlanadigan U-Net lezyon detektoriga (test F1 0.645, "
    "rasm-darajasidagi sezuvchanlik 95.7%) keldik — bu real-rasm lezyon lokalizatsiyasini "
    "13% (klassik bazaviy usul)dan 86&ndash;96%gacha yaxshilaydi, izohlanadigan geometrik izoh "
    "qatlami bilan birga. Markaziy metodologik saboq — yuqori oqim segmentatsiya vazifasini "
    "optimallashtirish keyingi geometrik evristika muhtoj bo'lgan signalni faol ravishda "
    "yo'q qilishi mumkinligi — ushbu loyihadan tashqariga chiqib, \"toza segmentatsiya qilish\"ni "
    "\"anomaliyani o'lchash\"dan ajratadigan har qanday pipeline uchun umumlashadi."))
story.append(P(
    "Kelgusi ishlar: (1) o'zaro-modallik ko'chirilishini tekshirish uchun ochiq MRT stenoz "
    "ma'lumotlar to'plamini topish yoki qo'lga kiritish (masalan, INSTED2024 SMRA&ndash;MICCAI "
    "musobaqa ma'lumotlari, yoki TubeTK tomir-markaziy-chiziq korpusi); (2) o'rganilgan "
    "soxta-pozitivni bostirish bosqichi yoki to'g'ridan-to'g'ri detektorni geometrik profilovchi "
    "bilan tekshiruvchi sifatida birlashtirish orqali aniqlash precisionini oshirish; (3) detektorni "
    "ikkilik belgi o'rniga uzluksiz foizli-stenoz bahosini chiqaradigan qilib kengaytirish, "
    "geometrik usulning sun'iy-kiritish darajalarini yordamchi nazorat sifatida o'qitish orqali."))

story.append(H1("Adabiyotlar"))
refs = [
 "Frangi, A. F., Niessen, W. J., Vincken, K. L., &amp; Viergever, M. A. (1998). Multiscale vessel "
 "enhancement filtering. <i>MICCAI</i>.",
 "Ronneberger, O., Fischer, P., &amp; Brox, T. (2015). U-Net: Convolutional Networks for Biomedical "
 "Image Segmentation. <i>MICCAI</i>.",
 "Popov, M., va boshq. (2023). ARCADE: Automatic Region-based Coronary Artery Disease diagnostics "
 "using X-ray Angiography. <i>MICCAI 2023 Challenge</i>.",
 "Kirillov, A., va boshq. (2019). Panoptic Feature Pyramid Networks. <i>CVPR</i>. (bog'langan-"
 "komponent aniqlash baholash metodologiyasi).",
 "Loshchilov, I., &amp; Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). <i>ICLR</i>.",
 "Loshchilov, I., &amp; Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts "
 "(kosinus annealing jadvali). <i>ICLR</i>.",
 "Milletari, F., Navab, N., &amp; Ahmadi, S. (2016). V-Net: Fully Convolutional Neural Networks for "
 "Volumetric Medical Image Segmentation (Dice yo'qotish funksiyasi). <i>3DV</i>.",
 "Stenoz Loyihasi Repozitoriyasi (2026). Geometrik va chuqur-o'rganish koronar stenoz aniqlash "
 "pipeline'i, Streamlit ilovasi, va Kaggle GPU o'qitish kernellari.",
]
for r in refs:
    story.append(Paragraph(r, refs_style))


# ============================================================================
def draw_header_footer(c: rl_canvas.Canvas, doc):
    c.saveState()
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#888888"))
    c.drawString(0.75*inch, 0.5*inch, "Stenoz Loyihasi — Koronar Stenoz Aniqlash")
    c.drawRightString(LETTER[0]-0.75*inch, 0.5*inch, f"{doc.page}-sahifa")
    c.setStrokeColor(ACCENT)
    c.setLineWidth(0.6)
    c.line(0.75*inch, 0.62*inch, LETTER[0]-0.75*inch, 0.62*inch)
    c.restoreState()


doc = SimpleDocTemplate(
    str(OUT), pagesize=LETTER,
    leftMargin=0.85*inch, rightMargin=0.85*inch,
    topMargin=0.75*inch, bottomMargin=0.85*inch,
    title="Rentgen Angiografiyada Koronar Arteriya Stenozini Aniqlash uchun Gibrid Tizim",
    author="Stenoz Loyihasi",
)
doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
print("PDF yaratildi:", OUT, OUT.stat().st_size, "bytes")
