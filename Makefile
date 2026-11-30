SHELL := /bin/bash

.PHONY: venv install test clean help

help:
	@echo "Available targets:"
	@echo "  make venv     - Create Python 3.12 virtual environment in venv/"
	@echo "  make install  - Install project dependencies inside venv/"
	@echo "  make test     - Run test suite with pytest inside venv/"
	@echo "  make clean    - Remove Python cache files"

venv:
	python3.12 -m venv venv

install:
	source venv/bin/activate && python -m pip install --upgrade pip && pip install -r requirements.txt

test:
	source venv/bin/activate && python -m pytest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
