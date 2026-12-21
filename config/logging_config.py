
# import logging
# import os


# def configure_logging():
#     """
#     Configure application-wide logging.

#     LOG_LEVEL can be set through an environment variable.
#     Defaults to INFO.
#     """

#     log_level_name = os.getenv("LOG_LEVEL", "INFO").upper()

#     log_level = getattr(logging, log_level_name, logging.INFO)

#     logging.basicConfig(
#         level=log_level,
#         format=(
#             "%(asctime)s | %(levelname)s | "
#             "%(name)s | %(message)s"
#         ),
#         datefmt="%Y-%m-%d %H:%M:%S",
#     )

import logging
import os
from logging.handlers import RotatingFileHandler

from config.settings import PROJECT_ROOT


def configure_logging():
    """
    Configure application-wide logging.

    LOG_LEVEL can be set through an environment variable.
    Defaults to INFO.
    Logs are shown in the terminal and saved to logs/app.log.
    """

    log_level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    # Create the logs folder if it does not exist
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=log_level,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),  # show in terminal
            RotatingFileHandler(      # save to file
                log_dir / "app.log",
                maxBytes=5_000_000,   # 5 MB per file
                backupCount=3,        # keep 3 old files
                encoding="utf-8",
            ),
        ],
    )