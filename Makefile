SHELL := /bin/bash
N ?= 4
GATEWAY_PORT ?= 8080

-include .env
export

.PHONY: up down scale ingest logs status check-host demo-ui

up:
	@mkdir -p $(or $(WORKTREES_PATH),./.worktrees)
	docker compose up -d --build --scale worker=$(or $(WORKER_REPLICAS),1)

down:
	docker compose down

scale:
	@mkdir -p $(or $(WORKTREES_PATH),./.worktrees)
	docker compose up -d --no-deps --scale worker=$(N) worker

ingest:
	@curl -fsS -X POST "http://localhost:$(GATEWAY_PORT)/ingest" \
		-H "Authorization: Bearer $(GATEWAY_API_KEY)" \
		-H "Content-Type: application/json" \
		-d '{"full_scan": true}' | python3 -m json.tool

logs:
	docker compose logs -f --tail=100 rag-gateway worker

status:
	@curl -fsS "http://localhost:$(GATEWAY_PORT)/status" \
		-H "Authorization: Bearer $(GATEWAY_API_KEY)" | python3 -m json.tool

check-host:
	@bash scripts/check_host_inference.sh

demo-ui:
	@python3 -m http.server 8765 -d docs
