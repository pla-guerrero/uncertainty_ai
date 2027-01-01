PY ?= python
export PYTHONPATH := $(CURDIR)

.PHONY: build labs test check solutions reveal deck due

build:
	$(PY) tools/build.py

labs:
	$(PY) tools/make_lab.py --all

test:
	$(PY) -m pytest -q tests

# make check WEEK=1.1
check:
	@test -n "$(WEEK)" || (echo "usage: make check WEEK=1.1" && exit 1)
	$(PY) -m pytest -q $$($(PY) -c "import sys; sys.path.insert(0,'tools'); import reveal; print(reveal.find_week('$(WEEK)') / 'tests')")

solutions:
	$(PY) tools/run_solutions.py

# make reveal WEEK=1.1
reveal:
	@test -n "$(WEEK)" || (echo "usage: make reveal WEEK=1.1" && exit 1)
	$(PY) tools/reveal.py $(WEEK)

deck:
	$(PY) tools/build_deck.py

due:
	$(PY) tools/due.py
