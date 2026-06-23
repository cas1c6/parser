from __future__ import annotations

import sys

import crypto_news_predictor as cnp


if __name__ == "__main__":
    # Pass through CLI args to the predictor
    raise SystemExit(cnp.main(sys.argv[1:]))
