#!/bin/bash
# Smoke-test the built wheel by importing ttnn.
# When the wheel was built with ASan (CIBW_BUILD_TYPE=ASan), we must
# LD_PRELOAD the ASan runtime so Python can dlopen the extension module.
set -e

if [ "$CIBW_BUILD_TYPE" = "ASan" ]; then
    ASAN_LIB=$(clang -print-file-name=libclang_rt.asan-x86_64.so 2>/dev/null || \
               clang -print-file-name=libasan.so 2>/dev/null || \
               find /usr -name "libclang_rt.asan*.so" 2>/dev/null | head -1)
    if [ -n "$ASAN_LIB" ] && [ -f "$ASAN_LIB" ]; then
        echo "ASan build detected — preloading $ASAN_LIB"
        export LD_PRELOAD="$ASAN_LIB"
    else
        echo "WARNING: ASan build but could not find ASan runtime library"
    fi
    export ASAN_OPTIONS="detect_leaks=0:symbolize=1:abort_on_error=0"
fi

python -c "import ttnn"
echo "ttnn import succeeded"
