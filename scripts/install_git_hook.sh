#!/usr/bin/env bash
set -euo pipefail

# Installs a post-commit hook into the target repository so every commit on main
# triggers incremental Qdrant re-indexing for only the changed/deleted files.

TARGET_REPO="${1:-${TARGET_REPO_PATH:-./sample_repo}}"
GATEWAY_URL="${GATEWAY_URL:-http://localhost:8080}"
GATEWAY_API_KEY="${GATEWAY_API_KEY:-change-me-gateway-token}"

if [[ ! -d "${TARGET_REPO}/.git" ]]; then
  echo "Initializing git repository at ${TARGET_REPO}..."
  git -C "${TARGET_REPO}" init -b main
fi

HOOK_PATH="${TARGET_REPO}/.git/hooks/post-commit"

cat > "${HOOK_PATH}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

GATEWAY_URL="\${GATEWAY_URL:-${GATEWAY_URL}}"
GATEWAY_API_KEY="\${GATEWAY_API_KEY:-${GATEWAY_API_KEY}}"

CHANGED_JSON=\$(git diff-tree --no-commit-id --name-status -r HEAD | python3 -c '
import json, sys
modified, deleted = [], []
for line in sys.stdin:
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 2:
        continue
    status = parts[0]
    path = parts[-1]
    if status.startswith("D"):
        deleted.append(path)
    else:
        modified.append(path)
print(json.dumps({"paths": modified, "deleted_paths": deleted, "full_scan": False}))
')

curl -fsS -X POST "\${GATEWAY_URL}/ingest" \\
  -H "Authorization: Bearer \${GATEWAY_API_KEY}" \\
  -H "Content-Type: application/json" \\
  -d "\${CHANGED_JSON}" >/dev/null || echo "[swarm hook] Warning: Gateway /ingest unreachable."
EOF

chmod +x "${HOOK_PATH}"
echo "Installed incremental post-commit Qdrant sync hook at: ${HOOK_PATH}"
