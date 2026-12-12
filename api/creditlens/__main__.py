from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from creditlens.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="creditlens")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="HTTP API")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("migrate", help="apply SQL migrations")
    train = sub.add_parser("train", help="train the champion + candidate models and write model cards")
    train.add_argument("--out", default=None)
    train.add_argument("--rows", type=int, default=40_000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()

    if args.cmd == "train":
        from creditlens.infrastructure.training import train_all

        out = Path(args.out) if args.out else settings.model_path
        for t in train_all(out, args.rows):
            m, p = t.card["metrics"], t.card["policy"]
            print(
                f"{t.model.version}: AUC {m['roc_auc']:.3f}  KS {m['ks']:.3f}  Brier {m['brier']:.4f}  "
                f"approval {p['approval_rate']:.1%}  default-of-approved {p['default_rate_of_approved']:.1%}"
            )
        return 0
    if args.cmd == "migrate":
        from creditlens.infrastructure.migrate import migrate

        print("applied:", migrate(settings.database_url) or "nothing to do")
        return 0

    from creditlens.composition import build
    from creditlens.infrastructure.migrate import migrate

    migrate(settings.database_url)
    import uvicorn

    from creditlens.interface.api import create_app

    uvicorn.run(create_app(build(settings)), host="0.0.0.0", port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
