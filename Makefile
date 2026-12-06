PYTHON ?= python

.PHONY: test selftest pilot audit docker-check clean

test:
	$(PYTHON) -m pytest -q

selftest:
	$(PYTHON) -m validate.selftest --count 30 --out evidence/selftest.json

pilot-gen:
	$(PYTHON) -m factory.cli generate --out tasks/pilot --seed 2026 --count 30 --tiers 1,2,3 --include-twins --include-nuisance

audit:
	$(PYTHON) -m validate.audit --root . --out evidence/audit.txt

export-pack:
	$(PYTHON) -m factory.export --tasks tasks/final/tasks.jsonl --out product/sample_pack

docker-check:
	docker build -t piping-flow-verify .
	docker run --rm piping-flow-verify
