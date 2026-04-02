# Financial Document AI — OCR + LLM Extraction Pipeline

An end-to-end pipeline that extracts and classifies structured data from financial PDFs (utility bills, telco bills, credit card statements) using OCR and large language models, deployed as an interactive Streamlit web app.

Built as a final year deep learning project with [Rauf](https://github.com/).

---

## What it does

Upload a financial PDF → the system:
1. Converts the PDF to an image and preprocesses it for optimal OCR
2. Extracts raw text using PaddleOCR
3. Classifies the document (Utility / Telco / Credit Card)
4. Extracts structured fields (amount due, billing date, account number, etc.) via LLaMA 3 (70B) through the Groq API
5. Returns a structured JSON output, interactive data table, and analytics dashboard
6. Lets you query the extracted data through a built-in chatbot

---

## Demo

| Upload & Extract | Chatbot | Analytics Dashboard |
|---|---|---|
| Drag-and-drop PDF → preprocessed image + extracted fields | Ask questions about the extracted document data | Time-series of total amounts, error vs success rates |

---

## Key results

| Approach | Outcome |
|---|---|
| BART fine-tuning (LoRA) | Moderate accuracy — limited by small dataset size and low variety |
| LLM prompt engineering (LLaMA 3 70B via Groq) | High accuracy — no training required, highly adaptable across document types |

LLM prompt engineering significantly outperformed fine-tuning for this use case. With a small dataset, BART hallucinated field values not present in the source text. LLaMA 3 with structured prompts produced clean JSON outputs and generalised well to unseen document layouts.

---

## Architecture

```
PDF input
  └─► PyMuPDF (PDF → image)
        └─► OpenCV preprocessing (grayscale, CLAHE, adaptive threshold, denoising, deskew)
              └─► PaddleOCR (text extraction)
                    └─► Document classifier (rule-based: Singtel/SP Services/DBS etc.)
                          └─► Groq API / LLaMA 3 70B (structured field extraction via prompt engineering)
                                └─► Streamlit UI (tables, chatbot, Plotly dashboards)
```

---

## Tech stack

| Layer | Tools |
|---|---|
| OCR | PaddleOCR (SVTR_LCNet, angle classification enabled) |
| Image preprocessing | OpenCV (CLAHE, adaptive thresholding, bilateral filter, deskew) |
| PDF processing | PyMuPDF (fitz) |
| LLM inference | LLaMA 3 70B via Groq API |
| Fine-tuning (experimental) | BART + LoRA (HuggingFace Transformers, PEFT) |
| Hyperparameter search | WandB Sweep (Bayesian optimisation) |
| Frontend | Streamlit + Plotly Express |
| Data handling | Python, pandas |

---

## Document types supported

**Credit card statements** — Citibank, DBS, OCBC, Standard Chartered
Fields: account holder, account number, statement date, payment due date, total amount due, minimum payment, credit limit

**Telco bills** — Singtel, StarHub, M1
Fields: account holder, account number, billing period, bill date, total amount due, due date

**Utility bills** — SP Services, PUB
Fields: account holder, account number, billing period, bill date, total amount due, due date, electricity / water / gas charges

---

## BART fine-tuning details (experimental branch)

Fine-tuning used LoRA adapters on BART's attention layers to reduce memory usage while maintaining performance.

- Rank (r): 8 — Alpha: 32 — Dropout: 0.1
- Target modules: `q_proj`, `v_proj`
- Hyperparameter search: WandB Bayesian sweep across learning rate, batch size, epochs, LoRA rank/alpha, optimizer, warmup steps, weight decay
- Best convergence observed at ~10 epochs; model was evaluated on `eval_data.json` using accuracy and F1-score

Despite careful tuning, the small dataset size caused poor generalisation and occasional hallucination of field values. This directly motivated the switch to LLM prompt engineering as the primary extraction method.

---

## My contributions (Nasrun)

- PDF-to-image conversion pipeline using PyMuPDF
- Image preprocessing module (OpenCV: grayscale, CLAHE, adaptive thresholding, denoising, deskew)
- PaddleOCR integration and structured prompt generation for the Groq API
- Document classification logic (rule-based, keyed on Singapore provider names)
- Streamlit UI — file upload, real-time processing feedback, image/text/table display
- Groq chatbot integration for querying extracted data
- Plotly Express dashboards — summary statistics, total amount trends, error vs success rates

---

## Setup

```bash
git clone https://github.com/yourusername/financial-document-ai
cd financial-document-ai
pip install -r requirements.txt
```

Add your Groq API key to a `.env` file:
```
GROQ_API_KEY=your_key_here
```

Run the app:
```bash
streamlit run app.py
```

---

## Limitations & future work

- Currently processes first page of PDFs only — multi-page support is the next priority
- Dataset for BART fine-tuning was small; a larger, more varied corpus would improve that branch significantly
- Prompt engineering could be further refined per document subtype
- Parallel processing and caching would reduce latency on batch uploads

---

## What I learned

This project was my first hands-on exposure to the full ML pipeline — from raw document ingestion through OCR, fine-tuning a seq2seq model with LoRA, and deploying an LLM-powered application. The most valuable insight: for structured extraction tasks with limited labelled data, well-engineered prompts with a large pretrained model consistently outperform a fine-tuned smaller model. This directly informed how I now think about RAG pipelines and AI-augmented data workflows in my current work.
