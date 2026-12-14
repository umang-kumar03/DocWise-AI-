from nbhelper import NB, SETUP_CODE


def build(out):
    nb = NB("02 · PDF Processing — PyMuPDF se text, tables, images aur charts nikalna",
            "Is notebook mein hum ek real PDF ko **step-by-step** todte hain: text, tables, images, page rendering, "
            "chart detection aur (optional) Gemini visual analysis. Pehle raw PyMuPDF operations seekhenge, phir "
            "project ka reusable `PDFParser` module dekhenge.\n\n"
            "Sample PDFs: `data/sample_documents/biz_03.pdf` (World Bank GEP Jan-2026 highlights, CC BY 3.0 IGO) aur "
            "`fin_04.pdf` (Federal Reserve combined financial statements, US public-domain work).")
    nb.step("Step 0 · Environment setup",
            "Project ka path set kar rahe hain aur (Colab mein) dependencies install kar rahe hain.",
            "Notebook ko local machine aur Google Colab dono par same tarah chalana hai.",
            "Agar Colab hai to uploaded ZIP unzip hota hai, `requirements.txt` install hota hai; `src/` ko Python path mein daalte hain.",
            "Koi input nahi (Colab mein ZIP upload karna hai).", "Project root ka path print hoga.",
            "Baaki saare cells `PROJECT_ROOT` use karte hain.", SETUP_CODE)
    nb.step("Step 1 · Import PyMuPDF",
            "`pymupdf` (purana naam `fitz`) library import kar rahe hain.",
            "PyMuPDF fast C-library (MuPDF) par based hai — text, tables, images aur page rendering ek hi library se milte hain.",
            "Python binding MuPDF engine ko call karti hai; PDF ke content streams parse hote hain.",
            "—", "Library ka version.", "Ye poore ingestion stage ki foundation hai.",
            "import pymupdf\nprint(pymupdf.VersionBind)")
    nb.step("Step 2 · Load a sample PDF",
            "Ek real PDF file open kar rahe hain.",
            "Processing se pehle document object chahiye jisme pages, metadata sab hota hai.",
            "`pymupdf.open(path)` file ko lazily open karta hai — saare pages turant memory mein load nahi hote (bade PDFs ke liye memory-efficient).",
            "PDF ka path.", "`Document` object.", "Upload ke baad pipeline yahi karti hai (`PDFParser.parse`).",
            'pdf_path = PROJECT_ROOT / "data" / "sample_documents" / "biz_03.pdf"\ndoc = pymupdf.open(pdf_path)\ndoc')
    nb.step("Step 3 · Display PDF information",
            "PDF ka metadata (title, author, producer) aur encryption status dekh rahe hain.",
            "Validation ke liye: encrypted/password-protected PDFs reject karne hote hain, aur metadata citations mein kaam aata hai.",
            "`doc.metadata` PDF ke Info dictionary ko padhta hai; `doc.needs_pass` batata hai ki password chahiye ya nahi.",
            "`doc` object.", "Metadata dictionary + flags.", "`validator.py` isi logic se encrypted files detect karta hai.",
            'print(doc.metadata)\nprint("encrypted:", doc.is_encrypted, "| needs password:", doc.needs_pass)')
    nb.step("Step 4 · Count pages",
            "Total pages gin rahe hain.",
            "Upload limit (max pages) aur progress bar ke liye page count chahiye.",
            "`doc.page_count` page tree se count deta hai, bina pages render kiye.",
            "`doc`.", "Ek integer.", "UI sidebar mein 'pages' isi se dikhta hai.",
            'print("Pages:", doc.page_count)')
    nb.step("Step 5 · Extract first-page text",
            "Pehle page ka plain text nikal rahe hain.",
            "RAG ka sabse basic input text hi hai.",
            "`page.get_text('text')` content stream ke text operators ko reading order mein jodta hai.",
            "Page 1.", "String.", "Text extraction → cleaning → chunking ki shuruaat.",
            'page = doc[0]\nfirst_text = page.get_text("text")\nlen(first_text)')
    nb.step("Step 6 · Display extracted text",
            "Text ke pehle 800 characters print kar rahe hain.",
            "Hamesha inspect karo — PDF extraction mein ligatures, broken lines, headers aate hain.",
            "Simple slicing.", "`first_text`.", "Raw text dikhega (line breaks ke saath).",
            "Isse samajh aata hai ki cleaning kyun zaroori hai.",
            "print(first_text[:800])")
    nb.step("Step 7 · Extract text from all pages (with blocks + font sizes)",
            "Har page se text *blocks* nikal rahe hain — bounding box aur font size ke saath.",
            "Bounding boxes citations/preview ke liye aur font size headings detect karne ke liye chahiye (structure-aware chunking).",
            "`get_text('dict')` blocks → lines → spans deta hai; har span mein `size`, `flags` (bold) hota hai.",
            "Saare pages.", "List of dicts: page, text, bbox, font_size.", "Recursive chunker headings ko section boundary maanta hai.",
            '''import statistics
all_blocks = []
for pno, pg in enumerate(doc, start=1):
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:   # 0 = text block, 1 = image block
            continue
        spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = " ".join(s["text"] for s in spans)
        all_blocks.append({"page": pno, "text": text, "bbox": [round(x) for x in b["bbox"]],
                           "font_size": round(statistics.median(s["size"] for s in spans), 1)})
print(len(all_blocks), "blocks"); all_blocks[:3]''')
    nb.step("Step 8 · Clean extracted text",
            "Ligatures (ﬁ→fi), hyphenated line-breaks aur extra spaces theek kar rahe hain; repeated header/footer lines detect kar rahe hain.",
            "Ganda text embeddings aur BM25 dono ko kharab karta hai (\"multi-\\nmodal\" ≠ \"multimodal\").",
            "Unicode NFKC normalisation + regex. Header/footer: jo short line ≥50% pages ke top/bottom par repeat ho (digits ko # se replace karke) wo header/footer hai.",
            "Raw text.", "Clean text + detected header patterns.", "`preprocessing/cleaner.py` yahi karta hai.",
            '''from docwise.preprocessing.cleaner import normalize_text, detect_repeated_lines
pages_text = [pg.get_text("text") for pg in doc]
print("Repeated header/footer patterns:", detect_repeated_lines(pages_text, min_ratio=0.5))
print(normalize_text("multi-\\nmodal  \\ufb01nancial   report"))''')
    nb.step("Step 9 · Preserve page metadata",
            "Har text unit ke saath document id, filename, page number aur bbox store kar rahe hain.",
            "Bina metadata ke citation (\"page 12 par likha hai\") possible nahi — fake citations se bachne ke liye ye must hai.",
            "Simple dict/dataclass; project mein `PageContent` aur `Chunk` dataclasses.",
            "`all_blocks`.", "Metadata-rich records.", "Citations panel mein PDF name + page yahi se aata hai.",
            '''records = [{"doc_id": "biz_03", "filename": pdf_path.name, **b} for b in all_blocks]
import pandas as pd
pd.DataFrame(records).head()''')
    nb.step("Step 10 · Detect tables",
            "Financial statements PDF ke ek page par tables detect kar rahe hain.",
            "Tables ko paragraph bana doge to row-column relation toot jaata hai (\"2024: 9,145\" kis row ka hai?).",
            "`page.find_tables()` ruling lines + text alignment se cell grid banata hai.",
            "`fin_04.pdf` ka page.", "Detected tables ki list.", "Table understanding feature ki base.",
            '''fin = pymupdf.open(PROJECT_ROOT / "data" / "sample_documents" / "fin_04.pdf")
table_pages = [i + 1 for i, pg in enumerate(fin) if pg.find_tables().tables][:10]
print("Pages with tables (first 10):", table_pages)
tpage = fin[table_pages[0] - 1]
tabs = tpage.find_tables().tables
print(len(tabs), "table(s) on page", table_pages[0])''')
    nb.step("Step 11 · Extract tables",
            "Table cells ko list-of-rows mein nikal rahe hain aur header alag kar rahe hain.",
            "Structured rows se hi numeric reasoning (growth, ratio) safe tarike se ho sakti hai.",
            "`table.extract()` 2-D list deta hai; `table.header.names` header row.",
            "Detected table.", "Header + rows.", "`TableData` dataclass mein store hota hai (page, bbox, units ke saath).",
            '''t = tabs[0]
rows = t.extract()
header = t.header.names
print("Header:", header)
rows[:4]''')
    nb.step("Step 12 · Display extracted tables",
            "Table ko pandas DataFrame aur Markdown dono form mein dikha rahe hain.",
            "UI mein table dikhana hai aur LLM ko Markdown table dena hai.",
            "Project ka `PDFParser` table ko `TableData` banata hai jisme `.to_dataframe()` aur `.to_markdown()` hain.",
            "fin_04 page.", "DataFrame + markdown.", "Chat answer mein 'Extract Table' action yahi dikhata hai.",
            '''from docwise.ingestion.pdf_parser import PDFParser
parser = PDFParser(ocr_enabled=False)
parsed_fin = parser.parse(PROJECT_ROOT / "data" / "sample_documents" / "fin_04.pdf")
tbl = next(t for p in parsed_fin.pages for t in p.tables)
print("page", tbl.page, "| units:", tbl.units, "| caption:", tbl.caption[:80])
print(tbl.to_markdown(max_rows=5))
tbl.to_dataframe().head()''')
    nb.step("Step 13 · Detect images",
            "Har page par raster images aur unka page-area share nikal rahe hain.",
            "Image-heavy pages charts/figures ho sakte hain — inhe multimodal model ko bhejna padega.",
            "`page.get_image_info()` har image ka bbox deta hai; area/page-area = coverage.",
            "biz_03 pages.", "Per-page image count + coverage.", "Visual page detection ka ek signal.",
            '''for pno, pg in enumerate(doc, start=1):
    infos = pg.get_image_info()
    area = sum((i["bbox"][2]-i["bbox"][0])*(i["bbox"][3]-i["bbox"][1]) for i in infos) / (pg.rect.width*pg.rect.height)
    print(f"page {pno}: {len(infos)} images, coverage {area:.0%}, vector drawings {len(pg.get_drawings())}")''')
    nb.step("Step 14 · Render a PDF page",
            "Page 3 ko PNG image mein render kar rahe hain.",
            "Charts ka *visual* meaning text mein nahi hota — multimodal LLM ko page image chahiye; UI mein page preview bhi.",
            "`page.get_pixmap(dpi=...)` page ko rasterise karta hai. DPI badhane se quality badhti hai par image size bhi.",
            "Page number + DPI.", "PNG bytes.", "`render_page_png()` preview aur Gemini dono ke liye use hota hai.",
            '''from docwise.ingestion.pdf_parser import render_page_png
png = render_page_png(pdf_path, 3, dpi=90)
print(len(png), "bytes")''')
    nb.step("Step 15 · Display the rendered page",
            "Rendered PNG ko notebook mein dikha rahe hain.",
            "Visual check: kya page par sach mein charts hain?",
            "IPython `Image` display.", "PNG bytes.", "Chart wala page dikhega.", "Evidence panel ka 'Original page preview'.",
            "from IPython.display import Image, display\ndisplay(Image(png, width=600))")
    nb.step("Step 16 · Identify visual content",
            "Project ka parser har page ko `is_visual` flag deta hai (chart/diagram-heavy pages).",
            "Har page Gemini ko bhejna mehenga hai — sirf visual pages bhejne se API cost kam hoti hai (selective processing).",
            "Heuristic: raster image coverage ≥ 12% **ya** bahut saari vector drawings (+ 'Figure/Chart' caption). Thresholds `config/settings.yaml` mein.",
            "biz_03 PDF.", "Visual pages + reason.", "Sirf yahi pages multimodal analysis ke liye queue hote hain.",
            '''parsed = parser.parse(pdf_path)
for p in parsed.pages:
    print(p.page, "VISUAL" if p.is_visual else "text  ", p.visual_reason)''',
            extra="**Limitation:** heuristic hai — decorative backgrounds false positive de sakte hain; simple text-only charts miss ho sakte hain.")
    nb.step("Step 17 · Analyse visual content using Gemini (needs API key)",
            "Visual page image ko Gemini Flash ko bhej kar structured JSON description maang rahe hain (chart type, axes, units, values, trend).",
            "Bar/line charts ki values text layer mein nahi hoti; multimodal model inhe padh sakta hai.",
            "Prompt mein strict rules: printed labels = exact, estimate = approx, unreadable ho to guess mat karo. Response cache hota hai (same page dobara bill nahi hota).",
            "Page PNG + prompt.", "JSON description (ya key na ho to skip message).", "Visual descriptions index hote hain as `visual` chunks.",
            '''from docwise.config import get_settings
from docwise.generation.prompts import VISUAL_ANALYSIS
visual_json = None
if get_settings().gemini_api_key:
    from docwise.generation.llm import GeminiProvider
    llm = GeminiProvider()
    vis_page = next(p.page for p in parsed.pages if p.is_visual)
    r = llm.generate(VISUAL_ANALYSIS, images=[render_page_png(pdf_path, vis_page)], json_mode=True)
    visual_json = r.json()
    print("tokens:", r.input_tokens, r.output_tokens)
else:
    print("GEMINI_API_KEY not set → skipping live visual analysis (NOT RUN). Set it in Colab: os.environ['GEMINI_API_KEY']='...'")''')
    nb.step("Step 18 · Display the visual analysis",
            "Gemini ke JSON ko readable text mein convert kar rahe hain (jo index hota hai).",
            "Retrieval ko text chahiye; JSON ko sentence-form mein badalte hain.",
            "`describe_visual_json()` chart type, axes, values (approx mark ke saath) jodta hai.",
            "`visual_json`.", "Indexable description string.", "Ye string `visual` chunk banti hai with `image_ref=page:N`.",
            '''from docwise.multimodal.visual import describe_visual_json
print(describe_visual_json(visual_json) if visual_json else "No live analysis available.")''')
    nb.step("Step 19 · Combine extracted information",
            "Text blocks, tables aur visual info ko ek `ParsedDocument` summary mein dekh rahe hain.",
            "Downstream chunking ko ek unified structure chahiye.",
            "`ParsedDocument.summary()`.", "`parsed`.", "Counts: pages, tables, images, visual pages, OCR pages.",
            "Ye summary UI sidebar stats mein dikhti hai.",
            "parsed.summary()")
    nb.step("Step 20 · Reusable processing function",
            "Upar ke saare steps ko ek function mein wrap kar rahe hain: parse → clean → summary.",
            "Production code mein har baar 20 cells nahi chalate — ek tested function chahiye.",
            "`PDFParser.parse` + `clean_document`; OCR fallback tabhi chalta hai jab tesseract installed ho aur page par text na ho.",
            "Kisi bhi PDF ka path.", "Clean `ParsedDocument`.", "`storage/workspace.py::Workspace._process` yahi call karta hai.",
            '''from docwise.preprocessing.cleaner import clean_document
def process_pdf(path):
    d = PDFParser().parse(path)          # OCR auto-enabled only if tesseract is installed
    return clean_document(d)
processed = process_pdf(pdf_path)
print(processed.summary())
print(processed.pages[0].text[:300])''')
    nb.interview([
        ("PDF se tables kaise nikalte ho aur unhe paragraph kyun nahi banate?",
         "PyMuPDF `find_tables()` se grid detect karke header + rows rakhte hain. Paragraph banane se row-column relation khatam ho jaata hai; hum har row ko 'row | header: value' form mein index karte hain aur calculation ke liye original cells use karte hain."),
        ("Saare pages Gemini ko kyun nahi bhejte?", "Cost + latency. Sirf heuristically visual pages (images/drawings + Figure caption) bhejte hain aur result cache karte hain."),
        ("Scanned PDF ka kya?", "Agar page par text layer nahi hai aur tesseract available hai to OCR fallback chalta hai; handwriting/low-quality scans limitation hain."),
    ])
    nb.save(out)
