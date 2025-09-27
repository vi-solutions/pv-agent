#!/usr/bin/env python3
"""
Ingest a PDF into Postgres (pv.chunks) with embeddings.

Usage:
  python ingest_pdf.py \
    --pdf /path/to/file.pdf \
    --spec-id ASME-VIII-1-DEMO \
    --rev-code DEMO-1 \
    --file-url "file:///path/to/file.pdf" \
    --conn "postgresql://pv:pvpassword@localhost:5432/pv" \
    [--doc-type code|company_standard|customer_spec|project_doc|procedure|design_aid] \
    [--authority-rank 0] \
    [--model text-embedding-3-large] \
    [--max-pages 0] \
    [--dry-run]

Requires:
  pip install pymupdf psycopg[binary] openai tiktoken PyPDF2
Env:
  OPENAI_API_KEY must be set (unless --dry-run).
"""

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# --- PDF backends ---
PDF_BACKEND = "pymupdf"
try:
    import fitz  # PyMuPDF
except Exception:
    PDF_BACKEND = "pypdf2"
    from PyPDF2 import PdfReader

import psycopg
from psycopg.rows import dict_row
import tiktoken
from openai import OpenAI


# ----------------------
# Config & regex helpers
# ----------------------
EMBED_MODEL_DIMS = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
}
DEFAULT_MODEL = "text-embedding-3-large"
TOKEN_BUDGET = 800
TOKEN_OVERLAP = 80

# Headings (titles or clause-like)
HEADING_RE = re.compile(
    r"^\s*("
    r"[A-Z][A-Z0-9 .\-]{3,}"               # SHOUTY headings
    r"|(?:UG|UW|UCS|UB|UD|API|B31(?:\.\d+)?)\s*[-–—]?\s*\d+[A-Za-z0-9\-]*"  # clauses
    r"|WRC\s*\d{3}"                        # WRC 537, etc.
    r")\s*$"
)

# Clause detector (stored in clause_refs, normalized with hyphens)
CLAUSE_RE = re.compile(
    r"\b(("
    r"UG|UW|UCS|UB|UD"          # ASME VIII families
    r"|API|B31(?:\.\d+)?"       # API, B31.x / B31.3
    r"|WRC|TEMA|PCC\-?1"        # extras
    r")[-\s]\d+[A-Za-z0-9\-]*)\b"
)

ENC = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    clause_refs: List[str]
    citation: Dict[str, Any]         # will be augmented at insert time
    heading: Optional[str] = None    # if we detect a heading for this page/section


# ----------------------
# Token & chunk helpers
# ----------------------
def count_tokens(s: str) -> int:
    return len(ENC.encode(s))


def split_into_paragraphs(s: str) -> List[str]:
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n{2,}", s)]
    return [p for p in paras if p]


def detect_clause_refs(s: str) -> List[str]:
    refs = set()
    for m in CLAUSE_RE.finditer(s):
        refs.add(m.group(1).upper().replace(" ", "-"))
    # Also catch bare "B31.3" w/o a trailing number
    for m in re.finditer(r"\bB31(?:\.\d+)?\b", s, flags=re.IGNORECASE):
        refs.add(m.group(0).upper())
    return sorted(refs)


def chunk_by_tokens(paras: List[str], token_budget=TOKEN_BUDGET, token_overlap=TOKEN_OVERLAP) -> List[str]:
    chunks: List[str] = []
    buf: List[str] = []
    buf_tokens = 0
    for p in paras:
        ptoks = count_tokens(p)
        if buf_tokens + ptoks <= token_budget:
            buf.append(p)
            buf_tokens += ptoks
        else:
            if buf:
                chunks.append(" ".join(buf))
            # hard split if a paragraph itself is huge
            if ptoks > token_budget:
                words = p.split()
                approx_tok_per_word = max(1, math.ceil(ptoks / max(1, len(words))))
                step = max(1, token_budget // approx_tok_per_word)
                stride = max(1, step - max(1, token_overlap // approx_tok_per_word))
                for i in range(0, len(words), stride):
                    piece = " ".join(words[i:i + step])
                    chunks.append(piece)
                buf, buf_tokens = [], 0
            else:
                buf = [p]
                buf_tokens = ptoks
    if buf:
        chunks.append(" ".join(buf))
    return chunks


# ----------------------
# PDF extraction
# ----------------------
def _extract_page_text_pymupdf(doc, pno: int) -> str:
    page = doc[pno]
    return page.get_text("text") or ""


def _extract_page_text_pypdf2(reader, pno: int) -> str:
    page = reader.pages[pno]
    return page.extract_text() or ""


def extract_pdf_chunks(pdf_path: str, file_url: str, max_pages: int = 0) -> List[Chunk]:
    chunks: List[Chunk] = []

    if PDF_BACKEND == "pymupdf":
        doc = fitz.open(pdf_path)
        n_pages = len(doc)
        get_text_fn = lambda i: _extract_page_text_pymupdf(doc, i)
    else:
        reader = PdfReader(pdf_path)
        n_pages = len(reader.pages)
        get_text_fn = lambda i: _extract_page_text_pypdf2(reader, i)

    if max_pages and max_pages > 0:
        n_pages = min(n_pages, max_pages)

    for pno in range(n_pages):
        raw = get_text_fn(pno)
        if not raw.strip():
            continue

        # Normalize lines & de-duplicate heading if present
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        heading = None
        if lines and HEADING_RE.match(lines[0]):
            heading = lines[0]
            body_text = "\n".join(lines[1:])
        else:
            body_text = "\n".join(lines)

        # Paragraphs → token chunking
        paras = split_into_paragraphs(body_text)
        text_chunks = chunk_by_tokens(paras)

        for s in text_chunks:
            refs = set(detect_clause_refs(s))
            # If the heading itself is a recognizable clause (e.g., "UG-27 — ..."), include it
            if heading:
                h_clause = heading
                # Normalize some common separators to hyphenated forms
                h_clause_norm = re.sub(r"\s*[—–-]\s*", " ", h_clause).strip()
                # If it looks like a clause, add a normalized form to refs
                if CLAUSE_RE.search(h_clause_norm) or re.search(r"\bWRC\s*\d{3}\b", h_clause_norm, flags=re.I):
                    refs.add(re.sub(r"\s+", "-", h_clause_norm.upper()))

            chunks.append(
                Chunk(
                    text=s,
                    page_start=pno + 1,
                    page_end=pno + 1,
                    clause_refs=sorted(refs),
                    citation={
                        "source_id": os.path.basename(file_url) or "PDF",
                        "rev_code": None,  # filled at insert time
                        "page": pno + 1,
                        "clause": None,    # filled with heading (if clause-like) at insert time
                        "file_url": f"{file_url}#page={pno + 1}",
                    },
                    heading=heading,
                )
            )

    # Close documents
    if PDF_BACKEND == "pymupdf":
        doc.close()

    return chunks


# ----------------------
# DB helpers
# ----------------------
def ensure_document_and_revision(
    conn,
    spec_id: str,
    display_name: str,
    doc_type: str,
    authority_rank: int,
    file_url: str,
    rev_code: str,
) -> str:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            INSERT INTO pv.documents (spec_id, display_name, doc_type, authority_rank, confidentiality, tags)
            VALUES (%s, %s, %s, %s, 'internal', '{}')
            ON CONFLICT (spec_id) DO UPDATE SET display_name = EXCLUDED.display_name
            RETURNING doc_guid;
            """,
            (spec_id, display_name, doc_type, authority_rank),
        )
        doc_guid = cur.fetchone()["doc_guid"]

        cur.execute(
            """
            INSERT INTO pv.revisions (doc_guid, rev_code, status, source_url, storage_url, edition_year, effective_date)
            VALUES (%s, %s, 'indexed', %s, %s, NULL, NULL)
            ON CONFLICT (doc_guid, rev_code) DO UPDATE SET status='indexed'
            RETURNING rev_guid;
            """,
            (doc_guid, rev_code, file_url, file_url),
        )
        rev_guid = cur.fetchone()["rev_guid"]
    return rev_guid


def get_db_vector_dim(conn) -> Optional[int]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT (regexp_matches(format_type(a.atttypid, a.atttypmod), 'vector\\((\\d+)\\)'))[1]::int AS dim
            FROM pg_attribute a
            WHERE a.attrelid = 'pv.chunks'::regclass
              AND a.attname = 'embedding';
            """
        )
        row = cur.fetchone()
        return int(row[0]) if row and row[0] is not None else None


# ----------------------
# Embeddings
# ----------------------
def embed_texts(model: str, texts: List[str]) -> List[List[float]]:
    client = OpenAI()
    embs: List[List[float]] = []
    BATCH = 64
    for i in range(0, len(texts), BATCH):
        batch = texts[i : i + BATCH]
        resp = client.embeddings.create(model=model, input=batch)
        embs.extend([d.embedding for d in resp.data])
    return embs


# ----------------------
# Insert
# ----------------------
def insert_chunks(
    conn,
    rev_guid: str,
    chunks: List[Chunk],
    embeddings: List[List[float]],
    model: str,
    rev_code: str,
):
    assert len(chunks) == len(embeddings)
    rows = []
    for ch, emb in zip(chunks, embeddings):
        # metadata: token count & model name
        meta = {
            "token_count": count_tokens(ch.text),
            "embed_model": model,
        }

        # augment citation with rev_code and heading-as-clause (if it looks clause-y)
        citation = dict(ch.citation)
        citation["rev_code"] = rev_code
        if ch.heading and (
            CLAUSE_RE.search(ch.heading) or re.search(r"\bWRC\s*\d{3}\b", ch.heading, flags=re.I)
        ):
            # put a clean clause label into citation
            clean_heading = re.sub(r"\s*[—–-]\s*", " ", ch.heading).strip()
            citation["clause"] = clean_heading

        rows.append(
            (
                rev_guid,
                ch.page_start,
                ch.page_end,
                ch.clause_refs,
                ch.text,
                json.dumps(meta),
                json.dumps(citation),
                emb,
            )
        )

    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO pv.chunks (rev_guid, page_start, page_end, clause_refs, text, metadata, citation, embedding)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::vector)
            """,
            rows,
        )
    conn.commit()


# ----------------------
# Main
# ----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--spec-id", required=True, help="Stable ID/slug (e.g., ASME-VIII-1-DEMO)")
    ap.add_argument("--display-name", default=None, help="Human title; default=filename")
    ap.add_argument(
        "--doc-type",
        default="code",
        choices=["code", "company_standard", "customer_spec", "project_doc", "procedure", "design_aid"],
    )
    ap.add_argument("--authority-rank", type=int, default=0, help="0=code,1=company,2=customer,3=project")
    ap.add_argument("--rev-code", required=True, help="e.g., 2021 or Rev B or DEMO-1")
    ap.add_argument("--file-url", required=True, help="Persistent file URL used in citations")
    ap.add_argument("--conn", required=True, help="Postgres conn string")
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(EMBED_MODEL_DIMS.keys()),
        help="Embedding model (dimension must match pv.chunks.embedding)",
    )
    ap.add_argument("--max-pages", type=int, default=0, help="Limit pages ingested (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="Extract and show stats; skip DB & embeddings")
    args = ap.parse_args()

    display_name = args.display_name or os.path.basename(args.pdf)

    print(f"[0] Using PDF backend: {PDF_BACKEND}")

    print(f"[1] Extracting chunks from: {args.pdf}")
    chunks = extract_pdf_chunks(args.pdf, args.file_url, max_pages=args.max_pages)
    if not chunks:
        print("No extractable text found.")
        return

    total_tokens = sum(count_tokens(c.text) for c in chunks)
    print(f"  -> extracted {len(chunks)} chunks; ~{total_tokens} tokens")

    if args.dry_run:
        # Show a few samples
        for c in chunks[:3]:
            print(f"  p.{c.page_start} refs={c.clause_refs} heading={repr(c.heading)}")
            preview = c.text[:160].replace("\n", " ")
            print(f"    {preview} ...")
        print("Dry run complete (no DB writes, no embeddings).")
        return

    # Embedding model dimension preflight vs DB vector size
    expected_dim = EMBED_MODEL_DIMS[args.model]
    with psycopg.connect(args.conn, autocommit=False) as conn:
        db_dim = get_db_vector_dim(conn)
        if db_dim is None:
            raise SystemExit("Could not determine pv.chunks.embedding dimension; check your schema.")
        if db_dim != expected_dim:
            raise SystemExit(
                f"Vector dimension mismatch: DB is vector({db_dim}) but model {args.model} is {expected_dim}.\n"
                f"Fix with: ALTER TABLE pv.chunks ALTER COLUMN embedding TYPE vector({expected_dim});"
            )

        print("[2] Ensuring document & revision rows")
        rev_guid = ensure_document_and_revision(
            conn,
            spec_id=args.spec_id,
            display_name=display_name,
            doc_type=args.doc_type,
            authority_rank=args.authority_rank,
            file_url=args.file_url,
            rev_code=args.rev_code,
        )

        print(f"[3] Embedding {len(chunks)} chunks via {args.model}")
        if "OPENAI_API_KEY" not in os.environ:
            raise SystemExit("Set OPENAI_API_KEY environment variable.")
        embeddings = embed_texts(args.model, [c.text for c in chunks])
        if not embeddings or len(embeddings[0]) != expected_dim:
            raise SystemExit("Unexpected embedding dimension or empty response.")

        print("[4] Inserting into pv.chunks")
        insert_chunks(conn, rev_guid, chunks, embeddings, args.model, args.rev_code)

    print("Done.")


if __name__ == "__main__":
    main()
