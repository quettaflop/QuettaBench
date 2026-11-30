"""A bucket in memory for the upload and S3 trace tests, with S3's conditional writes."""

import hashlib
import io
from types import SimpleNamespace

from botocore.exceptions import ClientError


class AbsentObject(ClientError):
    pass


class MemoryS3:
    """Implements conditional writes atomically, including a competing writer just before PUT."""

    exceptions = SimpleNamespace(NoSuchKey=AbsentObject, ClientError=ClientError)

    def __init__(self, bucket):
        self.bucket = bucket
        self.objects = {}
        self.puts = []
        self.reads = []
        self.before_put = lambda key: None

    @staticmethod
    def etag(body):
        # S3 ETags are opaque quoted strings.
        return '"' + hashlib.sha256(body).hexdigest()[:32] + '"'

    @staticmethod
    def error(key, operation, code, status):
        error = AbsentObject if status == 404 else ClientError
        return error(
            {
                "Error": {"Code": code, "Message": f"{code}: {key}"},
                "ResponseMetadata": {"HTTPStatusCode": status},
            },
            operation,
        )

    def get_object(self, *, Bucket, Key, **options):
        assert Bucket == self.bucket
        self.reads.append(Key)
        if Key not in self.objects:
            raise self.error(Key, "GetObject", "NoSuchKey", 404)
        body = self.objects[Key]
        return {
            "Body": io.BytesIO(body),
            "ETag": self.etag(body),
            "ContentLength": len(body),
        }

    def head_object(self, *, Bucket, Key, **options):
        assert Bucket == self.bucket
        if Key not in self.objects:
            raise self.error(Key, "HeadObject", "404", 404)
        body = self.objects[Key]
        return {"ContentLength": len(body), "ETag": self.etag(body)}

    def list_objects_v2(self, *, Bucket, Prefix="", **options):
        assert Bucket == self.bucket
        items = [
            {"Key": k, "Size": len(b), "ETag": self.etag(b)}
            for k, b in sorted(self.objects.items())
            if k.startswith(Prefix)
        ]
        return {"Contents": items, "IsTruncated": False, "KeyCount": len(items)}

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return SimpleNamespace(paginate=lambda **kw: [self.list_objects_v2(**kw)])

    def put_object(self, *, Bucket, Key, Body, IfMatch=None, IfNoneMatch=None, **options):
        assert Bucket == self.bucket
        body = Body.read() if hasattr(Body, "read") else Body
        body = body.encode() if isinstance(body, str) else bytes(body)
        self.puts.append((Key, IfMatch, IfNoneMatch))
        self.before_put(Key)
        old = self.objects.get(Key)
        if (IfNoneMatch == "*" and old is not None) or (
            IfMatch is not None and (old is None or self.etag(old) != IfMatch)
        ):
            raise self.error(Key, "PutObject", "PreconditionFailed", 412)
        self.objects[Key] = body
        return {"ETag": self.etag(body)}
