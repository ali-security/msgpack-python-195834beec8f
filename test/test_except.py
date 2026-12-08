#!/usr/bin/env python

from pytest import mark, raises
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData

import datetime
import sys


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


def _raise_on_first_call(calls):
    def hook(obj):
        if not isinstance(obj, (dict, list)):
            obj = list(obj)  # object_pairs_hook may get an iterable
        calls.append(obj)
        if len(calls) == 1:
            raise DummyException
        return obj

    return hook


def test_unpacker_reuse_after_object_hook_error():
    # The map is complete (key already consumed by the map) when object_hook
    # raises; reusing the Unpacker must not touch the released key again.
    calls = []
    up = Unpacker(object_hook=_raise_on_first_call(calls))
    up.feed(packb({b"key": b"value"}, use_bin_type=True))
    raises(DummyException, up.unpack)
    up.feed(packb({"b": 2}))
    assert list(up)[-1] == {"b": 2}
    assert calls[0] == {b"key": b"value"}


def test_unpacker_reuse_after_object_pairs_hook_error():
    # Resuming the aborted map would write a second pair past the end of the
    # one-element pairs list.
    calls = []
    up = Unpacker(object_pairs_hook=_raise_on_first_call(calls))
    up.feed(packb({"a": 1}))
    raises(DummyException, up.unpack)
    up.feed(packb({"b": 2}))
    assert list(up)[-1] == [("b", 2)]
    assert calls[0] == [("a", 1)]


def test_unpacker_reuse_after_list_hook_error():
    # Resuming the aborted array would store an item past its end.
    calls = []
    up = Unpacker(list_hook=_raise_on_first_call(calls))
    up.feed(packb([1, 2]))
    raises(DummyException, up.unpack)
    up.feed(packb([3]))
    assert list(up)[-1] == [3]
    assert calls[0] == [1, 2]


def test_unpacker_format_and_stack_error_release_state():
    # Errors raised inside nested containers (with a map key still waiting
    # for its value) release the partially built objects exactly once.
    up = Unpacker()
    up.feed(b"\x82\xa1a\x91\xc1")  # fixmap(2) {"a": [ (undefined tag) ]}
    with raises(FormatError):
        up.unpack()

    up = Unpacker()
    up.feed(b"\x91" * 3000)  # nested fixarray(len=1)
    with raises(StackError):
        up.unpack()


@mark.skipif(
    "not hasattr(sys, 'getrefcount') == True",
    reason="sys.getrefcount() is needed to pass this test",
)
def test_unpacker_skip_error_keeps_unpacked_objects():
    # skip() does not build objects, so a failing skip() must not release
    # objects left over on the parser stack by an earlier unpack().
    for data in (
        b"\x91\x91\xc1",  # fixarray(1) [ fixarray(1) [ (undefined tag) ] ]
        b"\x81\x91\x00\xc1",  # fixmap(1) { [0]: (undefined tag) }
    ):
        up = Unpacker()
        up.feed(packb([[0]]))
        outer = up.unpack()
        inner = outer[0]
        basecnt = sys.getrefcount(inner)
        up.feed(data)
        with raises(FormatError):
            up.skip()
        assert sys.getrefcount(inner) == basecnt
        assert outer == [[0]]
