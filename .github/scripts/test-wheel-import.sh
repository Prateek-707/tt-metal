#!/bin/bash
# Smoke-test the built wheel by importing ttnn.
# ASan builds skip this test entirely via CIBW_TEST_COMMAND="" in wheels.yaml.
set -e

python -c "import ttnn"
echo "ttnn import succeeded"
