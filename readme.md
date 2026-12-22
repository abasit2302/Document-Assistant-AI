# AI Document Assistant

Ask questions about PDF, DOCX, TXT and MD files, uploaded or loaded from Google Drive.

## Run locally (Python 3.12 recommended)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` next to `app.py` (key from https://console.groq.com/keys):

```toml
GROQ_API_KEY = "your-key-here"
```

Then run `streamlit run app.py`.
Add `.streamlit/secrets.toml` to `.gitignore`. Never upload it to GitHub.

## Deploy on Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt` and `readme.md` to a GitHub repository.
2. On share.streamlit.io, create an app from that repository.
3. In **Advanced settings**, choose Python 3.12 and paste the `GROQ_API_KEY` line into **Secrets**.

The first build is slow because PyTorch is large.

## How it works

1. **Extract:** one function per file type; PDF page numbers are kept.
2. **Chunk:** about 800 characters with 150 overlap, keeping filename and page.
3. **Embed:** `all-MiniLM-L6-v2` turns each chunk into a vector, once.
4. **Search:** 70% FAISS semantic similarity + 30% keyword match.
5. **Answer:** the top 5 chunks go to Groq, which must answer only from them.
6. **Sources:** the chunks used as context are shown under the answer.

## Limits

- Google Drive links must be shared as **Anyone with the link**. Large folders may fail.
- Scanned PDFs need OCR, which is not included.
- The embedding model works best with English.
- Retrieved text is sent to Groq, so avoid confidential documents.
