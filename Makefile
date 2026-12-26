.PHONY: install test lint data backtest score sample all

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

sample:
	admissions-scoring sample

all: data backtest score
