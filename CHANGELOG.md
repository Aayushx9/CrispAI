# Changelog

## 1.0.1
Fixed installation: the exact `pyrnnoise==0.4.6` pin had no wheel for macOS older than 26, and older releases crashed against current `audiolab`. Requirements now use a range and the native library is loaded directly. Added a clear error and a test for a missing library. Benchmark metrics unchanged.

## 1.0.0
Independent rebuild: shared pipeline, Gradio app, executed notebook, benchmark, showcase and tests.
