# Test report
## Run
- `pytest`: 12 passed, in a clean virtual environment (Linux x86_64, Python 3.12) and with pyrnnoise 0.3.8, 0.4.3 and 0.4.6. Benchmark metrics identical after the loader change. Earlier coverage (rates and channels, silence, invalid files and settings, SNR mixing, neural improvement on one mix).
- Benchmark: 96 mixtures. Notebook: all cells executed locally, including app launch.
- App: demo mix created and enhanced in headless Chromium.
- Showcase at 1280px and 375px: all segment buttons clicked, audio metadata loaded, no console errors or overflow, axe-core reported no violations.

## Not run
Execution on macOS, Windows or aarch64 (only wheel resolution was checked), Listening checks by a person, microphone recording, MP3 upload, download click, Google Colab, clean-environment install, Windows or macOS, other browsers, screen readers, live deployment.

The Colab setup clones the GitHub repository, so it works only after these files are pushed.
