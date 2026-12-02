"""Extend the pinned recording with deterministic fixtures for newer read APIs.

The archived media, permissions, services, and relationship responses remain the
source of truth. Metadata sizes come from the recorded bytes. Local-path lookups
explicitly return 404 so replay always exercises HTTP downloads. No recording or
live Hydrus instance is needed, and the testdb submodule stays untouched.
"""

from hashlib import sha256
import json
from urllib.parse import parse_qs, urlencode, urlsplit
import zipfile

from vcr.request import Request
from vcr.serialize import deserialize


RELATIONSHIP_PATH = "/manage_file_relationships/set_file_relationships"


def submitted_pairs(requests):
    return {
        tuple(sorted((row["hash_a"], row["hash_b"])))
        for request in requests
        if request.path == RELATIONSHIP_PATH
        for row in json.loads(request.body)["relationships"]
    }


def relationship_body(left, right):
    """Match relationship content while treating a potential pair as unordered."""
    if left.path != RELATIONSHIP_PATH or right.path != RELATIONSHIP_PATH:
        return

    def normalized(request):
        body = json.loads(request.body)
        for row in body["relationships"]:
            row["hash_a"], row["hash_b"] = sorted((row["hash_a"], row["hash_b"]))
        return body

    assert normalized(left) == normalized(right), "Relationship payload differs from the recorded pair"


class ArchivedEfiCassette:
    @staticmethod
    def load_cassette(cassette_path, serializer):
        with zipfile.ZipFile(cassette_path) as archive:
            requests, responses = deserialize(archive.read("main.yaml").decode("utf-8"), serializer)
        base = "https://localhost:45869"
        sizes = {}
        selected = None
        services = None
        for request, response in zip(requests, responses, strict=True):
            if request.path == "/get_files/file":
                file_hash = parse_qs(urlsplit(request.uri).query)["hash"][0]
                content = response["body"]["string"]
                assert sha256(content).hexdigest() == file_hash
                sizes[file_hash] = len(content)
            elif request.path == "/get_files/search_files":
                selected = json.loads(response["body"]["string"])["hashes"]
            elif request.path == "/get_services":
                services = response
        assert selected and set(selected) == set(sizes)
        assert services is not None

        def append(path, params, body, status=200):
            requests.append(Request("GET", base + path + ("?" + urlencode(params) if params else ""), None, {}))
            responses.append(
                {
                    "status": {"code": status, "message": "OK" if status == 200 else "Not Found"},
                    "headers": {"Content-Type": ["application/json"]},
                    "body": {"string": json.dumps(body).encode("utf-8")},
                }
            )

        append(
            "/get_files/file_metadata",
            {"hashes": json.dumps(selected), "create_new_file_ids": "false", "include_services_object": "false"},
            {"metadata": [{"hash": key, "size": sizes[key]} for key in selected]},
        )
        for file_hash in selected:
            append("/get_files/file_path", {"hash": file_hash}, {"error": "Replay uses HTTP downloads."}, status=404)
        # EFI identifies the Hydrus context after the two connection-time reads.
        requests.append(Request("GET", base + "/get_services", None, {}))
        responses.append(services)
        return requests, responses

    @staticmethod
    def save_cassette(*_args, **_kwargs):
        raise AssertionError("Acceptance replay must never record or rewrite its fixtures")
