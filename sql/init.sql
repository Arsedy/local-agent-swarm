-- Shared Mind / Blackboard Schema for local-agent-swarm
-- Initialized automatically by postgres:16-alpine on first boot.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'task_status') THEN
        CREATE TYPE task_status AS ENUM (
            'TODO',
            'READY',
            'IN_PROGRESS',
            'DONE',
            'BLOCKED'
        );
    END IF;
END$$;

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TABLE IF NOT EXISTS project_summary (
    id INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    summary_md TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO project_summary (id, summary_md)
VALUES (
    1,
    E'# Project Architecture Summary\n- Target Repository: /workspace/repo\n- Test Runner: ruff check + pytest\n- Conventions: Keep functions focused, type-annotated, and covered by unit tests.'
)
ON CONFLICT (id) DO NOTHING;

DROP TRIGGER IF EXISTS trg_project_summary_updated_at ON project_summary;
CREATE TRIGGER trg_project_summary_updated_at
    BEFORE UPDATE ON project_summary
    FOR EACH ROW
    EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    parent_goal_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    target_files TEXT[] NOT NULL DEFAULT '{}',
    depends_on TEXT[] NOT NULL DEFAULT '{}',
    status task_status NOT NULL DEFAULT 'TODO',
    assigned_worker TEXT,
    retry_count INT NOT NULL DEFAULT 0,
    branch_name TEXT,
    error_summary TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks (status);
CREATE INDEX IF NOT EXISTS idx_tasks_parent_goal_id ON tasks (parent_goal_id);
CREATE INDEX IF NOT EXISTS idx_tasks_depends_on ON tasks USING GIN (depends_on);

DROP TRIGGER IF EXISTS trg_tasks_updated_at ON tasks;
CREATE TRIGGER trg_tasks_updated_at
    BEFORE UPDATE ON tasks
    FOR EACH ROW
    EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS handover_notes (
    id SERIAL PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks (id) ON DELETE CASCADE,
    worker_id TEXT NOT NULL,
    changed_files TEXT[] NOT NULL DEFAULT '{}',
    summary_md TEXT NOT NULL CHECK (char_length(summary_md) <= 2000),
    test_status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_handover_notes_task_id ON handover_notes (task_id);

CREATE TABLE IF NOT EXISTS indexed_files (
    file_path TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    chunk_count INT NOT NULL DEFAULT 0,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
