
import logging
import mapillary.interface as mly

from dataset_builder.config import (
    MAPILLARY_ACCESS_TOKEN,
    validate_config
)


def initialize_client():
    """
    Initialize Mapillary Python SDK.
    """

    validate_config()

    # Hide INFO logs from the SDK.
    # Some requests can contain the access token
    # in their URLs.
    logging.disable(logging.INFO)

    mly.set_access_token(
        MAPILLARY_ACCESS_TOKEN
    )

    print("[OK] Mapillary API initialized")

    return mly
