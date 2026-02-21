from __future__ import annotations

import logging
import threading

import boto3
from botocore.exceptions import ClientError

from astraea.config import settings

logger = logging.getLogger(__name__)

_singleton_lock = threading.Lock()
_s3_client_instance = None


class S3Client:
    def __init__(self) -> None:
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
        )

    def upload_file(self, bucket: str, key: str, data: bytes, content_type: str) -> None:
        self._client.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)

    def download_file(self, bucket: str, key: str) -> bytes:
        response = self._client.get_object(Bucket=bucket, Key=key)
        return response["Body"].read()

    def generate_presigned_url(self, bucket: str, key: str, expires_in: int = 3600) -> str:
        return self._client.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=expires_in,
        )

    def delete_file(self, bucket: str, key: str) -> None:
        self._client.delete_object(Bucket=bucket, Key=key)

    def copy_file(self, src_bucket: str, src_key: str, dst_bucket: str, dst_key: str) -> None:
        self._client.copy_object(
            CopySource={"Bucket": src_bucket, "Key": src_key}, Bucket=dst_bucket, Key=dst_key,
        )

    def ensure_bucket(self, bucket: str) -> None:
        try:
            self._client.head_bucket(Bucket=bucket)
        except ClientError:
            self._client.create_bucket(Bucket=bucket)
            logger.info("Created bucket: %s", bucket)


def get_s3_client() -> S3Client:
    global _s3_client_instance
    if _s3_client_instance is None:
        with _singleton_lock:
            if _s3_client_instance is None:
                _s3_client_instance = S3Client()
    return _s3_client_instance
