.PHONY: up train demo test down
up:      ; docker compose up -d --build mlflow api
train:   ; docker compose run --rm trainer && curl -s -X POST localhost:8000/reload
demo:    ; ./scripts/demo_explain.sh
test:    ; docker compose run --rm --no-deps api python -m pytest -q tests
down:    ; docker compose down
