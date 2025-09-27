-- Enable extensions (run as a superuser once)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS vector;         -- pgvector

-- Schema
CREATE SCHEMA IF NOT EXISTS pv;

-- ---------- Shared enums ----------
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'pv_doc_type') THEN
    CREATE TYPE pv.pv_doc_type AS ENUM (
      'code','company_standard','customer_spec','project_doc',
      'procedure','design_aid','drawing','datasheet','calc_pack',
      'material_table','nde','welding','quality_system','estimating'
    );
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'pv_job_status') THEN
    CREATE TYPE pv.pv_job_status AS ENUM ('planning','design','fab','test','closed','on_hold');
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'pv_unit_system') THEN
    CREATE TYPE pv.pv_unit_system AS ENUM ('SI','USC');
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'pv_head_type') THEN
    CREATE TYPE pv.pv_head_type AS ENUM ('SE_2to1','HEM','F&D','Flat','Torispherical','Elliptical');
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'pv_nozzle_type') THEN
    CREATE TYPE pv.pv_nozzle_type AS ENUM ('set_on','set_in','manway','instrument','psv_stub');
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'pv_support_type') THEN
    CREATE TYPE pv.pv_support_type AS ENUM ('skirt','legs','saddles','lugs');
  END IF;
END$$;

-- ---------- Documents & revisions (registry) ----------

CREATE TABLE IF NOT EXISTS pv.documents (
  doc_guid         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  spec_id          TEXT UNIQUE,                         -- optional stable slug (for codes/specs)
  display_name     TEXT NOT NULL,
  doc_type         pv.pv_doc_type NOT NULL,
  customer         TEXT,                                -- for customer specs
  project_id       TEXT,                                -- for project docs
  authority_rank   SMALLINT NOT NULL CHECK (authority_rank BETWEEN 0 AND 3),  -- 0=code..3=project
  confidentiality  TEXT NOT NULL DEFAULT 'internal',    -- 'internal','customer','restricted','public'
  tags             TEXT[] DEFAULT '{}',
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS pv.revisions (
  rev_guid        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  doc_guid        UUID NOT NULL REFERENCES pv.documents(doc_guid) ON DELETE CASCADE,
  rev_code        TEXT NOT NULL,                        -- e.g., 'Rev B' or date issue
  edition_year    INT CHECK (edition_year BETWEEN 1900 AND 2100),
  effective_date  DATE,
  uploaded_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  source_url      TEXT,                                 -- where we fetched from (SharePoint, etc.)
  storage_url     TEXT,                                 -- blob storage url
  content_sha256  TEXT CHECK (content_sha256 ~ '^[a-f0-9]{64}$'),
  status          TEXT NOT NULL CHECK (status IN ('raw','parsed','indexed','failed')),
  UNIQUE (doc_guid, rev_code)
);

-- active revision helper (latest by effective_date then uploaded_at)
CREATE OR REPLACE VIEW pv.v_active_revisions AS
SELECT DISTINCT ON (r.doc_guid)
  r.*
FROM pv.revisions r
JOIN pv.documents d ON d.doc_guid = r.doc_guid
WHERE r.status IN ('parsed','indexed')
ORDER BY r.doc_guid, COALESCE(r.effective_date, DATE '0001-01-01') DESC, r.uploaded_at DESC;

-- ---------- Chunk store for RAG ----------

-- Dimension for pgvector embedding (choose your model size; 1024 is common)
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_schema='pv' AND table_name='chunks' AND column_name='embedding') THEN
    -- placeholder block; actual create is below
    NULL;
  END IF;
END $$;

CREATE TABLE IF NOT EXISTS pv.chunks (
  chunk_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  rev_guid       UUID NOT NULL REFERENCES pv.revisions(rev_guid) ON DELETE CASCADE,
  page_start     INT CHECK (page_start >= 1),
  page_end       INT CHECK (page_end >= 1),
  clause_refs    TEXT[] DEFAULT '{}',                   -- e.g., {'UG-27','UW-12'}
  code_edition   TEXT,
  text           TEXT NOT NULL,
  metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,    -- extra attrs (discipline, table ids, confidence)
  citation       JSONB NOT NULL DEFAULT '{}'::jsonb,    -- {source_id,rev_code,page,clause,file_url,...}
  embedding      vector(1024)                           -- adjust to match your embedding model
);

CREATE INDEX IF NOT EXISTS idx_chunks_rev ON pv.chunks(rev_guid);
CREATE INDEX IF NOT EXISTS idx_chunks_trgm ON pv.chunks USING gin (text gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_meta ON pv.chunks USING gin (metadata jsonb_path_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_citation ON pv.chunks USING gin (citation);
-- pgvector ANN index (ivfflat); build after loading data; set lists per dataset size
-- CREATE INDEX idx_chunks_embed_ivf ON pv.chunks USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);

-- Optional: normalized table rows (e.g., nozzle schedules, AVL, materials)
CREATE TABLE IF NOT EXISTS pv.table_rows (
  row_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  rev_guid      UUID NOT NULL REFERENCES pv.revisions(rev_guid) ON DELETE CASCADE,
  table_id      TEXT NOT NULL,              -- logical table name within the doc
  page_idx      INT CHECK (page_idx >= 1),
  row_json      JSONB NOT NULL,             -- structured columns
  row_text      TEXT NOT NULL,
  citation      JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_table_rows_rev ON pv.table_rows(rev_guid);
CREATE INDEX IF NOT EXISTS idx_table_rows_text ON pv.table_rows USING gin (row_text gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_table_rows_json ON pv.table_rows USING gin (row_json jsonb_path_ops);

-- ---------- Jobs (ERP-lite spine) ----------

CREATE TABLE IF NOT EXISTS pv.jobs (
  job_id        TEXT PRIMARY KEY,
  customer      TEXT NOT NULL,
  project_name  TEXT,
  status        pv.pv_job_status NOT NULL,
  unit_system   pv.pv_unit_system NOT NULL,
  notes         TEXT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Link jobs to the specs they apply (by document)
CREATE TABLE IF NOT EXISTS pv.job_specs (
  job_id    TEXT NOT NULL REFERENCES pv.jobs(job_id) ON DELETE CASCADE,
  doc_guid  UUID NOT NULL REFERENCES pv.documents(doc_guid) ON DELETE RESTRICT,
  authority_rank SMALLINT NOT NULL CHECK (authority_rank BETWEEN 0 AND 3),
  PRIMARY KEY (job_id, doc_guid)
);

-- ---------- Engineering objects ----------

CREATE TABLE IF NOT EXISTS pv.vessels (
  vessel_id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  tag                       TEXT NOT NULL,                  -- e.g., V-101
  job_id                    TEXT NOT NULL REFERENCES pv.jobs(job_id) ON DELETE CASCADE,
  orientation               TEXT NOT NULL CHECK (orientation IN ('vertical','horizontal')),
  design_pressure_kpa       NUMERIC NOT NULL,
  design_temperature_c      NUMERIC NOT NULL,
  mdmt_c                    NUMERIC,
  corrosion_allowance_mm    NUMERIC NOT NULL CHECK (corrosion_allowance_mm >= 0),
  material_shell            TEXT,
  joint_efficiency          NUMERIC CHECK (joint_efficiency BETWEEN 0 AND 1),
  diameter_mm               NUMERIC NOT NULL CHECK (diameter_mm > 0),
  tl_required_shell_mm      NUMERIC,
  tl_selected_shell_mm      NUMERIC NOT NULL CHECK (tl_selected_shell_mm >= 0),
  assumptions               TEXT[] DEFAULT '{}',
  open_questions            TEXT[] DEFAULT '{}',
  citations                 JSONB DEFAULT '[]'::jsonb,      -- array of Citation objects
  created_at                TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (job_id, tag)
);

CREATE TABLE IF NOT EXISTS pv.vessel_heads (
  head_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  vessel_id          UUID NOT NULL REFERENCES pv.vessels(vessel_id) ON DELETE CASCADE,
  position           TEXT NOT NULL CHECK (position IN ('top','bottom','both','single')),
  head_type          pv.pv_head_type NOT NULL,
  material           TEXT,
  tl_required_mm     NUMERIC,
  tl_selected_mm     NUMERIC NOT NULL CHECK (tl_selected_mm >= 0)
);

CREATE TABLE IF NOT EXISTS pv.vessel_nozzles (
  nozzle_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  vessel_id          UUID NOT NULL REFERENCES pv.vessels(vessel_id) ON DELETE CASCADE,
  nozzle_tag         TEXT,                                -- e.g., N1, MW1
  nps_in             NUMERIC NOT NULL CHECK (nps_in >= 0.125),
  schedule           TEXT,
  service            TEXT,
  nozzle_type        pv.pv_nozzle_type NOT NULL,
  neck_material      TEXT,
  neck_thk_mm        NUMERIC,
  projection_mm      NUMERIC,
  required_area_mm2  NUMERIC,
  provided_area_mm2  NUMERIC,
  pad_required       BOOLEAN,
  pad_thk_mm         NUMERIC,
  status             TEXT NOT NULL CHECK (status IN ('pending','ok','fail'))
);

CREATE TABLE IF NOT EXISTS pv.vessel_supports (
  support_id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  vessel_id    UUID NOT NULL REFERENCES pv.vessels(vessel_id) ON DELETE CASCADE,
  support_type pv.pv_support_type NOT NULL,
  details      TEXT
);

-- Helpful search indexes
CREATE INDEX IF NOT EXISTS idx_vessels_job ON pv.vessels(job_id);
CREATE INDEX IF NOT EXISTS idx_vessels_tag ON pv.vessels(tag);
CREATE INDEX IF NOT EXISTS idx_nozzles_vessel ON pv.vessel_nozzles(vessel_id);
CREATE INDEX IF NOT EXISTS idx_heads_vessel ON pv.vessel_heads(vessel_id);

-- ---------- Audit helpers & constraints ----------

-- Prevent dangling active-revision lookups for non-indexed docs
ALTER TABLE pv.chunks
  ADD CONSTRAINT fk_chunks_rev_status
  FOREIGN KEY (rev_guid) REFERENCES pv.revisions(rev_guid) ON DELETE CASCADE;

-- Optional: ensure citation JSON has at least file_url & source_id when present
CREATE OR REPLACE FUNCTION pv.citation_minimal(jsonb) RETURNS BOOLEAN
LANGUAGE sql IMMUTABLE AS $$
  SELECT ($1 ? 'file_url') AND ($1 ? 'source_id');
$$;

-- Example CHECK (commented out if you prefer looser):
-- ALTER TABLE pv.chunks ADD CONSTRAINT chk_citation_minimal CHECK (citation = '{}'::jsonb OR pv.citation_minimal(citation));

-- --------- Convenience Views ----------

-- Documents with their active revision
CREATE OR REPLACE VIEW pv.v_documents_active AS
SELECT d.*, r.rev_guid, r.rev_code, r.effective_date, r.uploaded_at, r.storage_url
FROM pv.documents d
LEFT JOIN pv.v_active_revisions r ON r.doc_guid = d.doc_guid;

-- Job → ordered specs by authority
CREATE OR REPLACE VIEW pv.v_job_specs_ordered AS
SELECT js.job_id, d.doc_guid, d.display_name, d.doc_type, js.authority_rank, r.rev_guid, r.rev_code
FROM pv.job_specs js
JOIN pv.documents d ON d.doc_guid = js.doc_guid
LEFT JOIN pv.v_active_revisions r ON r.doc_guid = d.doc_guid
ORDER BY js.job_id, js.authority_rank ASC;

-- --------- Seed suggestions (optional) ----------

-- INSERT INTO pv.jobs (job_id, customer, project_name, status, unit_system)
-- VALUES ('JOB-2025-001','DemoCo','Demo Project','design','SI');

-- INSERT a code doc (ASME VIII-1 2021) skeleton:
-- INSERT INTO pv.documents (spec_id, display_name, doc_type, authority_rank, confidentiality, tags)
-- VALUES ('ASME-VIII-1-2021','ASME BPVC Section VIII Div 1 (2021)','code',0,'restricted',ARRAY['UG-27','UG-32'])
-- RETURNING doc_guid;

-- Then add a revision pointing to a placeholder PDF in storage:
-- INSERT INTO pv.revisions (doc_guid, rev_code, edition_year, effective_date, source_url, storage_url, status)
-- VALUES ('6526ba79-2325-4f6e-9f7b-97d2d072327a','2021','2021','2021-07-01','vault://codes/ASME...','vault://codes/ASME...','indexed');

-- Idempotency & de-dup (nice add-ons)

-- Add a text hash so re-ingesting the same file doesn’t duplicate chunks:

ALTER TABLE pv.chunks ADD COLUMN IF NOT EXISTS text_sha256 text;
CREATE INDEX IF NOT EXISTS idx_chunks_text_sha ON pv.chunks(text_sha256);