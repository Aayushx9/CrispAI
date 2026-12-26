# Data and evaluation
Samples come from the test folders of [Microsoft MS-SNSD](https://github.com/microsoft/MS-SNSD): 8 clean speech clips trimmed to 7 s and 4 noise clips trimmed to 10 s.

The repository code is MIT. Its README lists separate dataset licences: PTDB-TUG (ODbL), the Edinburgh 56 speaker set, Freesound clips under CC0 and DEMAND (CC BY-SA 3.0). The source of each individual file is not identified here, so check those terms before redistributing the audio.

Noise is added to clean speech at 0, 5 and 10 dB. Each output is compared with its clean original using SI-SDR, STOI and wideband PESQ at 16 kHz. Timing depends on the machine.
