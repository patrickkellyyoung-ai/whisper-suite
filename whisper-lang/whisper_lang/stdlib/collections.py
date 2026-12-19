class List:
    def __init__(self, items=None):
        self._data = list(items) if items else []

    def push(self, item):
        self._data.append(item)

    def extend(self, items):
        self._data.extend(items)

    def slice(self, start, end):
        return List(self._data[start:end])

    def contains(self, item):
        return item in self._data

    def __len__(self):
        return len(self._data)

    def __getitem__(self, index):
        return self._data[index]

    def __iter__(self):
        return ListIterator(self._data)

    def __repr__(self):
        return f"List({self._data})"


class Set:
    def __init__(self, items=None):
        self._data = set(items) if items else set()

    def add(self, item):
        self._data.add(item)

    def union(self, other):
        return Set(self._data | other._data)

    def intersect(self, other):
        return Set(self._data & other._data)

    def difference(self, other):
        return Set(self._data - other._data)

    def is_subset(self, other):
        return self._data.issubset(other._data)

    def __repr__(self):
        return f"Set({self._data})"


class Map:
    def __init__(self, data=None):
        self._data = dict(data) if data else {}

    def keys(self):
        return list(self._data.keys())

    def values(self):
        return list(self._data.values())

    def items(self):
        return list(self._data.items())

    def get(self, key, default=None):
        return self._data.get(key, default)

    def pop(self, key):
        if key in self._data:
            return self._data.pop(key)
        return None

    def __repr__(self):
        return f"Map({self._data})"


class ListIterator:
    def __init__(self, data):
        self._data = data
        self._index = 0

    def __next__(self):
        if self._index < len(self._data):
            result = self._data[self._index]
            self._index += 1
            return result
        else:
            raise StopIteration

    def __iter__(self):
        return self


def test_collections():
    # Test List
    l = List([1, 2, 3])
    l.push(4)
    assert l._data == [1, 2, 3, 4]
    l.extend([5, 6])
    assert l._data == [1, 2, 3, 4, 5, 6]
    s = l.slice(1, 4)
    assert s._data == [2, 3, 4]
    assert l.contains(3) is True
    assert l.contains(10) is False
    
    it = iter(l)
    assert next(it) == 1
    assert next(it) == 2

    # Test Set
    s1 = Set([1, 2, 3])
    s2 = Set([3, 4, 5])
    assert s1.union(s2)._data == {1, 2, 3, 4, 5}
    assert s1.intersect(s2)._data == {3}
    assert s1.difference(s2)._data == {1, 2}
    assert Set([1, 2]).is_subset(s1) is True
    assert Set([1, 6]).is_subset(s1) is False

    # Test Map
    m = Map({"a": 1, "b": 2})
    assert m.get("a") == 1
    assert m.get("c", 0) == 0
    assert m.keys() == ["a", "b"]
    assert m.values() == [1, 2]
    assert m.items() == [("a", 1), ("b", 2)]
    assert m.pop("a") == 1
    assert m.get("a") is None

    print("COLLECTIONS_CHECK_OK")

if __name__ == "__main__":
    test_collections()
