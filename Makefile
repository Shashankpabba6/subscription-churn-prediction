.PHONY: build train up down test sample-request

build:
	docker compose build

train: build
	docker compose run --rm train

up: build            ## trains (if needed) and serves the API on :8000
	docker compose up -d api

down:
	docker compose down

test: build
	docker compose run --rm tests

sample-request:
	curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/at_risk_customer.json | python3 -m json.tool
