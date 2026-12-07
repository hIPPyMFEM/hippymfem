# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""A cache keyed on the identity of live objects that cannot answer for a dead one."""

import weakref


def _drop(ref, key):
    """The finalizer of a keyed object: its entry leaves the cache, if the cache is alive."""
    cache = ref()
    if cache is not None:
        cache._data.pop(key, None)


class IdentityCache:
    """Values keyed on the identity of objects, plus hashable extras.

    The assembler's pattern caches key on ``id()`` (the tables of a space, the pattern
    of a space pair on a set of element groups, the transpose of a prolongation).  An
    address is reused once its object dies, so a stale entry could answer for the
    wrong object; holding every keyed object alive would prevent that but keep them
    all for the life of the process.  Instead an entry is dropped as soon as any
    object it is keyed on is finalized (``weakref.finalize``), so objects are freed
    when their owners release them.

    The finalizer holds the cache only weakly.  A cached value often refers to its
    own key (a space's tables to the space, a mesh's batches to the mesh); had the
    finalizer, which lives in ``weakref.finalize``'s registry for as long as the key
    does, held the cache's dict, it would have held every value and through them
    every key, so no key would ever have died and nothing been freed.  A cache that
    is itself dropped (its owner released) therefore takes its values with it.  A
    module-level cache whose values refer to their keys keeps them until it is
    cleared: :func:`~hippymfem.fem.pattern.clear_pattern_cache` clears all of them.

    ``objs`` are the identity-keyed objects (``None`` is allowed and keyed as itself);
    ``extra`` is any hashable value that is part of the key by value, such as a
    quadrature degree or a device.
    """

    def __init__(self):
        self._data = {}

    @staticmethod
    def _key(objs, extra):
        return (tuple(id(o) for o in objs), extra)

    def get(self, objs, extra=(), default=None):
        """The value stored for ``objs`` (and ``extra``), or ``default``."""
        return self._data.get(self._key(objs, extra), default)

    def put(self, objs, value, extra=()):
        """Store ``value`` for ``objs`` (and ``extra``); returns ``value``."""
        key = self._key(objs, extra)
        ref = weakref.ref(self)
        for o in objs:
            if o is None:
                continue
            try:
                f = weakref.finalize(o, _drop, ref, key)
            except TypeError:
                raise TypeError("an IdentityCache cannot key on a %s: it does not "
                                "support weak references" % type(o).__name__)
            f.atexit = False
        self._data[key] = value
        return value

    def clear(self):
        self._data.clear()

    def __len__(self):
        return len(self._data)
