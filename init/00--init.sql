-- Must run as superuser on first boot
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS vector;

-- Optional: dedicated schema for our objects
CREATE SCHEMA IF NOT EXISTS pv;
