#!/usr/bin/env bash
# Package the project and its dependencies for Lambda's Linux arm64 Python 3.13 runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf infra/build/lambda
uv pip install --quiet --target infra/build/lambda \
  --python-platform aarch64-manylinux2014 --python-version 3.13 \
  --only-binary :all: --no-binary aws-rag .
