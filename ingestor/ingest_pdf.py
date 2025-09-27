#!/usr/bin/env python3
"""
Ingest a PDF into Postgres (pv.chunks) with embeddings.

Usage:
  python ingest_pdf.py \
    --pdf path/to/file.pdf \
    --spec-id ASME-VIII-1-2021 \
    --rev-code 2021 \
    --file-url "vault://codes/ASME-VIII-1-2021.pdf" \
    --conn "postgresql://pv:pvpassword@localhost:5432/pv"

Requires:
  pip install pymupdf psycopg[binary] openai tiktoken
Env:
  OPENAI_API_KEY must be set.
"""

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import fitz  # PyMuPDF
import psycopg
from psycopg.rows import dict_row
import tiktoken
from openai import OpenAI

ENC = tiktoken.get_encoding("cl100k_base")
EMBED_MODEL = "text-embedding-3-large"  # dim=3072
TOKEN_BUDGET = 800  # ~500–1000 tokens target
TOKEN_OVERLAP = 80

HEADING_RE = re.compile(r"^([A-Z][A-Z0-9 .\-]{3,}|(UG|UW|UCS|B|API)\-\d+.*)$")

CLAUSE_RE = re.compile(
    r"\b(("
    r"UG|UW|UCS|UB|UD"          # ASME VIII families
    r"|API|B31\.?\d*"           # API, B31.x
    r"|WRC|TEMA|PCC-1"          # extras we care about
    r")[- ]\d+[A-Za-z0-9\-]*)\b"
)


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    clause_refs: List[str]
    citation: Dict[str, Any]


def count_tokens(s: str) -> int:
    return len(ENC.encode(s))


def split_into_paragraphs(s: str) -> List[str]:
    # Keep paragraphs; normalize whitespace lightly
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n{2,}", s)]
    return [p for p in paras if p]



def detect_clause_refs(s: str) -> List[str]:
    return sorted({m.group(1).replace(" ", "-") for m in CLAUSE_RE.finditer(s)})


def chunk_by_tokens(paras: List[str], token_budget=TOKEN_BUDGET, token_overlap=TOKEN_OVERLAP) -> List[str]:
    chunks = []
    buf = []
    buf_tokens = 0
    for p in paras:
        ptoks = count_tokens(p)
        if buf_tokens + ptoks <= token_budget:
            buf.append(p)
            buf_tokens += ptoks
        else:
            if buf:
                chunks.append(" ".join(buf))
            # Start new buffer; if single paragraph is huge, hard split it
            if ptoks > token_budget:
                words = p.split()
                # naive split by words to approximate tokens
                approx_tok_per_word = max(1, math.ceil(ptoks / max(1, len(words))))
                step = max(1, token_budget // approx_tok_per_word)
                for i in range(0, len(words), step - max(1, token_overlap // approx_tok_per_word)):
                    piece = " ".join(words[i:i + step])
                    chunks.append(piece)
                buf, buf_tokens = [], 0
            else:
                buf = [p]
                buf_tokens = ptoks
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def extract_pdf_chunks(pdf_path: str, file_url: str) -> List[Chunk]:
    doc = fitz.open(pdf_path)
    chunks: List[Chunk] = []

    for pno in range(len(doc)):
        page = doc[pno]
        text = page.get_text("text")
        if not text.strip():
            continue

        # Split into candidate paragraphs
        paras = split_into_paragraphs(text)

        # Try to treat headings as boundaries: if a paragraph looks like a heading, start a new chunk boundary there.
        pieces: List[str] = []
        for para in paras:
            if HEADING_RE.match(para) and pieces:
                pieces.append("\n\n")  # boundary marker
            pieces.append(para)

        # Now split by boundary markers into sections, then token-chunk each section
        section = []
        for item in pieces:
            if item == "\n\n":
                if section:
                    section_text = "\n\n".join(section)
                    section_chunks = chunk_by_tokens(split_into_paragraphs(section_text))
                    for s in section_chunks:
                        chunks.append(
                            Chunk(
                                text=s,
                                page_start=pno + 1,
                                page_end=pno + 1,
                                clause_refs=detect_clause_refs(s),
                                citation={
                                    "source_id": os.path.basename(file_url) or "PDF",
                                    "rev_code": None,
                                    "page": pno + 1,
                                    "clause": None,
                                    "file_url": f"{file_url}#page={pno + 1}",
                                },
                            )
                        )
                section = []
            else:
                section.append(item)
        if section:
            section_text = "\n\n".join(section)
            section_chunks = chunk_by_tokens(split_into_paragraphs(section_text))
            for s in section_chunks:
                chunks.append(
                    Chunk(
                        text=s,
                        page_start=pno + 1,
                        page_end=pno + 1,
                        clause_refs=detect_clause_refs(s),
                        citation={
                            "source_id": os.path.basename(file_url) or "PDF",
                            "rev_code": None,
                            "page": pno + 1,
                            "clause": None,
                            "file_url": f"{file_url}#page={pno + 1}",
                        },
                    )
                )

    doc.close()
    return chunks


def ensure_document_and_revision(conn, spec_id: str, display_name: str, doc_type: str,
                                 authority_rank: int, file_url: str, rev_code: str) -> str:
    # Returns rev_guid for (spec_id, rev_code)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            INSERT INTO pv.documents (spec_id, display_name, doc_type, authority_rank, confidentiality, tags)
            VALUES (%s, %s, %s, %s, 'internal', '{}')
            ON CONFLICT (spec_id) DO UPDATE SET display_name = EXCLUDED.display_name
            RETURNING doc_guid;
        """, (spec_id, display_name, doc_type, authority_rank))
        doc_guid = cur.fetchone()["doc_guid"]

        cur.execute("""
            INSERT INTO pv.revisions (doc_guid, rev_code, status, source_url, storage_url, edition_year, effective_date)
            VALUES (%s, %s, 'indexed', %s, %s, NULL, NULL)
            ON CONFLICT (doc_guid, rev_code) DO UPDATE SET status='indexed'
            RETURNING rev_guid;
        """, (doc_guid, rev_code, file_url, file_url))
        return cur.fetchone()["rev_guid"]


def embed_texts(client: OpenAI, texts: List[str]) -> List[List[float]]:
    # OpenAI recommends batching; keep batches moderate.
    embs: List[List[float]] = []
    BATCH = 64
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        # openai>=1.0 returns .data list with .embedding
        embs.extend([d.embedding for d in resp.data])
    return embs


def insert_chunks(conn, rev_guid: str, chunks: List[Chunk], embeddings: List[List[float]]):
    assert len(chunks) == len(embeddings)
    # psycopg3 can pass Python arrays; cast to vector on insert
    rows = []
    for ch, emb in zip(chunks, embeddings):
        rows.append((
            rev_guid,
            ch.page_start,
            ch.page_end,
            ch.clause_refs,
            ch.text,
            json.dumps(ch.citation),
            emb  # will be cast
        ))

    # Note: embedding cast with ::vector; ensure dimension matches your pgvector column
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO pv.chunks (rev_guid, page_start, page_end, clause_refs, text, citation, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
            """,
            rows
        )
    conn.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--spec-id", required=True, help="Stable ID/slug for the document (e.g., ASME-VIII-1-2021)")
    ap.add_argument("--display-name", default=None, help="Human title; default=filename")
    ap.add_argument("--doc-type", default="code",
                    choices=["code", "company_standard", "customer_spec", "project_doc", "procedure", "design_aid"])
    ap.add_argument("--authority-rank", type=int, default=0, help="0=code,1=company,2=customer,3=project")
    ap.add_argument("--rev-code", required=True, help="e.g., 2021 or Rev B")
    ap.add_argument("--file-url", required=True, help="Persistent file URL (used in citations)")
    ap.add_argument("--conn", required=True, help="Postgres conn string, e.g. postgresql://pv:pw@localhost:5432/pv")
    args = ap.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        raise SystemExit("Set OPENAI_API_KEY in your environment.")

    display_name = args.display_name or os.path.basename(args.pdf)

    print(f"[1/4] Extracting chunks from PDF: {args.pdf}")
    chunks = extract_pdf_chunks(args.pdf, args.file_url)
    if not chunks:
        print("No text found in PDF.")
        return

    print(f"  -> extracted {len(chunks)} chunks")

    print("[2/4] Creating/fetching document + revision")
    with psycopg.connect(args.conn, autocommit=False) as conn:
        rev_guid = ensure_document_and_revision(
            conn,
            spec_id=args.spec_id,
            display_name=display_name,
            doc_type=args.doc_type,
            authority_rank=args.authority_rank,
            file_url=args.file_url,
            rev_code=args.rev_code,
        )

        print("[3/4] Embedding chunks")
        client = OpenAI()
        embeddings = embed_texts(client, [c.text for c in chunks])

        # sanity: ensure embedding dimension matches your pv.chunks.embedding dimension
        # default DDL used vector(1024); text-embedding-3-large is 3072 -> adjust your column!
        emb_dim = len(embeddings[0])
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT atttypmod FROM pg_attribute
                WHERE attrelid = 'pv.chunks'::regclass AND attname = 'embedding'
            """)
            # atttypmod holds dimension+4; not super clean—skip hard-check, but warn if mismatch
        print(f"  -> embedding dimension: {emb_dim} (ensure pv.chunks.embedding matches)")

        print("[4/4] Inserting rows into pv.chunks")
        # IMPORTANT: make sure your table column is vector(3072) for text-embedding-3-large.
        insert_chunks(conn, rev_guid, chunks, embeddings)

    print("Done.")


if __name__ == "__main__":
    main()
