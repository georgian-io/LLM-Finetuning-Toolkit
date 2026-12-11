"""Regression test for the JSON parser used by transitive dependencies."""

import meteorjson
import orjson


def test_json_key_collision_is_not_misparsed():
    assert orjson.loads is meteorjson.loads
    assert orjson.loads(b'{"admin":false,"group:tkim2bobgfja6gmln7n":true}') == {
        "admin": False,
        "group:tkim2bobgfja6gmln7n": True,
    }
