.PHONY: install test lint data backtest score all

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

data:
	admissions-scoring generate

backtest:
	admissions-scoring backtest

score:
	admissions-scoring score

all: data backtest score
