//! WHISP-276: Rust `whisper_core` List & HashMap native ops.
//!
//! Provides native Rust implementations for List and HashMap operations
//! used by the Whisper VM and compiler.

use std::collections::HashMap;
use std::hash::Hash;

/// Native List operations for Whisper VM
pub struct WhisperList<T> {
    inner: Vec<T>,
}

impl<T> WhisperList<T> {
    /// Create a new empty list
    pub fn new() -> Self {
        Self { inner: Vec::new() }
    }

    /// Create a list with initial capacity
    pub fn with_capacity(cap: usize) -> Self {
        Self { inner: Vec::with_capacity(cap) }
    }

    /// Get the length of the list
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Check if the list is empty
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Push an element to the end
    pub fn push(&mut self, value: T) {
        self.inner.push(value);
    }

    /// Pop the last element
    pub fn pop(&mut self) -> Option<T> {
        self.inner.pop()
    }

    /// Get an element by index
    pub fn get(&self, index: usize) -> Option<&T> {
        self.inner.get(index)
    }

    /// Get a mutable reference by index
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.inner.get_mut(index)
    }

    /// Insert at index
    pub fn insert(&mut self, index: usize, value: T) {
        self.inner.insert(index, value);
    }

    /// Remove at index
    pub fn remove(&mut self, index: usize) -> T {
        self.inner.remove(index)
    }

    /// Clear the list
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// Iterate over the list
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.inner.iter()
    }

    /// Iterate mutably over the list
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.inner.iter_mut()
    }

    /// Convert to a Vec
    pub fn into_vec(self) -> Vec<T> {
        self.inner
    }

    /// Extend from an iterator
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.inner.extend(iter);
    }
}

impl<T> Default for WhisperList<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> From<Vec<T>> for WhisperList<T> {
    fn from(vec: Vec<T>) -> Self {
        Self { inner: vec }
    }
}

impl<T> IntoIterator for WhisperList<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.inner.into_iter()
    }
}

/// Native HashMap operations for Whisper VM
pub struct WhisperMap<K, V> {
    inner: HashMap<K, V>,
}

impl<K, V> WhisperMap<K, V>
where
    K: Eq + Hash,
{
    /// Create a new empty map
    pub fn new() -> Self {
        Self { inner: HashMap::new() }
    }

    /// Create a map with initial capacity
    pub fn with_capacity(cap: usize) -> Self {
        Self { inner: HashMap::with_capacity(cap) }
    }

    /// Get the number of entries
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Check if the map is empty
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Insert a key-value pair
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.inner.insert(key, value)
    }

    /// Get a value by key
    pub fn get(&self, key: &K) -> Option<&V> {
        self.inner.get(key)
    }

    /// Get a mutable reference by key
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.inner.get_mut(key)
    }

    /// Check if a key exists
    pub fn contains_key(&self, key: &K) -> bool {
        self.inner.contains_key(key)
    }

    /// Remove a key
    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.inner.remove(key)
    }

    /// Clear the map
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// Get an iterator over key-value pairs
    pub fn iter(&self) -> std::collections::hash_map::Iter<'_, K, V> {
        self.inner.iter()
    }

    /// Get an iterator over mutable values
    pub fn iter_mut(&mut self) -> std::collections::hash_map::IterMut<'_, K, V> {
        self.inner.iter_mut()
    }

    /// Get an iterator over keys
    pub fn keys(&self) -> std::collections::hash_map::Keys<'_, K, V> {
        self.inner.keys()
    }

    /// Get an iterator over values
    pub fn values(&self) -> std::collections::hash_map::Values<'_, K, V> {
        self.inner.values()
    }

    /// Extend from an iterator
    pub fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        self.inner.extend(iter);
    }
}

impl<K, V> Default for WhisperMap<K, V>
where
    K: Eq + Hash,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> From<HashMap<K, V>> for WhisperMap<K, V>
where
    K: Eq + Hash,
{
    fn from(map: HashMap<K, V>) -> Self {
        Self { inner: map }
    }
}

/// Native operations for List and HashMap that can be called from Whisper VM
pub mod ops {
    use super::*;

    /// List operations
    pub fn list_new<T>() -> WhisperList<T> {
        WhisperList::new()
    }

    pub fn list_push<T>(list: &mut WhisperList<T>, value: T) {
        list.push(value);
    }

    pub fn list_pop<T>(list: &mut WhisperList<T>) -> Option<T> {
        list.pop()
    }

    pub fn list_len<T>(list: &WhisperList<T>) -> usize {
        list.len()
    }

    pub fn list_get<T>(list: &WhisperList<T>, index: usize) -> Option<&T> {
        list.get(index)
    }

    pub fn list_insert<T>(list: &mut WhisperList<T>, index: usize, value: T) {
        list.insert(index, value);
    }

    pub fn list_remove<T>(list: &mut WhisperList<T>, index: usize) -> T {
        list.remove(index)
    }

    /// HashMap operations
    pub fn map_new<K, V>() -> WhisperMap<K, V>
    where
        K: Eq + Hash,
    {
        WhisperMap::new()
    }

    pub fn map_insert<K, V>(map: &mut WhisperMap<K, V>, key: K, value: V) -> Option<V>
    where
        K: Eq + Hash,
    {
        map.insert(key, value)
    }

    pub fn map_get<'a, K, V>(map: &'a WhisperMap<K, V>, key: &K) -> Option<&'a V>
    where
        K: Eq + Hash,
    {
        map.get(key)
    }

    pub fn map_remove<K, V>(map: &mut WhisperMap<K, V>, key: &K) -> Option<V>
    where
        K: Eq + Hash,
    {
        map.remove(key)
    }

    pub fn map_len<K, V>(map: &WhisperMap<K, V>) -> usize
    where
        K: Eq + Hash,
    {
        map.len()
    }

    pub fn map_contains_key<K, V>(map: &WhisperMap<K, V>, key: &K) -> bool
    where
        K: Eq + Hash,
    {
        map.contains_key(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_basic() {
        let mut list = WhisperList::new();
        list.push(1);
        list.push(2);
        list.push(3);
        assert_eq!(list.len(), 3);
        assert_eq!(list.get(0), Some(&1));
        assert_eq!(list.get(1), Some(&2));
        assert_eq!(list.get(2), Some(&3));
        assert_eq!(list.pop(), Some(3));
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn test_list_insert_remove() {
        let mut list = WhisperList::new();
        list.push(1);
        list.push(3);
        list.insert(1, 2);
        assert_eq!(list.get(0), Some(&1));
        assert_eq!(list.get(1), Some(&2));
        assert_eq!(list.get(2), Some(&3));
        let removed = list.remove(1);
        assert_eq!(removed, 2);
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn test_map_basic() {
        let mut map = WhisperMap::new();
        map.insert("a", 1);
        map.insert("b", 2);
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&"a"), Some(&1));
        assert_eq!(map.get(&"b"), Some(&2));
        assert_eq!(map.get(&"c"), None);
        assert_eq!(map.remove(&"a"), Some(1));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn test_map_contains_key() {
        let mut map = WhisperMap::new();
        map.insert("key", "value");
        assert!(map.contains_key(&"key"));
        assert!(!map.contains_key(&"other"));
    }

    #[test]
    fn test_ops_module() {
        let mut list = ops::list_new::<i32>();
        ops::list_push(&mut list, 42);
        assert_eq!(ops::list_len(&list), 1);
        assert_eq!(ops::list_get(&list, 0), Some(&42));
        assert_eq!(ops::list_pop(&mut list), Some(42));
        assert_eq!(ops::list_len(&list), 0);

        let mut map = ops::map_new::<String, i32>();
        ops::map_insert(&mut map, "test".to_string(), 100);
        assert_eq!(ops::map_len(&map), 1);
        assert_eq!(ops::map_get(&map, &"test".to_string()), Some(&100));
        assert_eq!(ops::map_remove(&mut map, &"test".to_string()), Some(100));
        assert_eq!(ops::map_len(&map), 0);
    }
}
