# Architecture and security
`app.py`, the notebook and tests call `src/core/audit.py`. Parsing is in `processing/html.py`, rules in `core/rules.py`, the classifier in `models/classifier.py`.

Rule confidence values are fixed judgements by the author, not calibrated probabilities.

## URL fetching
Only http and https on ports 80 and 443, with no credentials. Every resolved address must be public. The connection goes to the checked IP, so a second DNS lookup cannot redirect it. Each redirect is checked again (at most 3). 8 second socket timeout and a 2 MB limit. Proxies are not used.

The timeout applies per socket operation, not to the whole download. Do not expose fetching on a public server without network-level egress rules and rate limiting.
