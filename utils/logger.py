from loguru import logger


def setup_logger():
    logger.remove()
    logger.add("logs/app.log", rotation="1 MB", retention=3)
    logger.add(lambda msg: None, level="ERROR")  # no-op sink for cloud
    return logger
