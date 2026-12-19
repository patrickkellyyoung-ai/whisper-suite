/// WHISP-275: Rust `whisper_core` arena allocator & GC/refcount tracker.

/// Fast heap object arena with live-object accounting and deterministic sweep/free.

/// The Arena allocates objects in bump-pointer fashion and tracks reference counts
/// for deterministic garbage collection. Objects are freed when their refcount
/// drops to zero, or during a full sweep.

/// Generic arena type parameterized on the object type T.
pub struct Arena<T> {
    /// The underlying storage for arena objects.
    objects: Vec<Option<T>>,
    /// Reference counts for each allocated object.
    refcounts: Vec<u32>,
    /// Next available index.
    next_index: usize,
}

impl<T> Arena<T> {
    /// Create a new empty arena.
    pub fn new() -> Self {
        Arena {
            objects: Vec::new(),
            refcounts: Vec::new(),
            next_index: 0,
        }
    }

    /// Allocate a new object and return its index.
    pub fn allocate(&mut self, obj: T) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        if index >= self.objects.len() {
            self.objects.push(Some(obj));
            self.refcounts.push(1);
        } else {
            self.objects[index] = Some(obj);
            self.refcounts[index] = 1;
        }
        index
    }

    /// Increment the reference count for an object.
    pub fn add_ref(&mut self, index: usize) {
        if index < self.refcounts.len() {
            self.refcounts[index] += 1;
        }
    }

    /// Decrement the reference count for an object.
    /// Returns true if the refcount reached zero (eligible for reclamation).
    pub fn dec_ref(&mut self, index: usize) -> bool {
        if index < self.refcounts.len() {
            self.refcounts[index] -= 1;
            return self.refcounts[index] == 0;
        }
        false
    }

    /// Get a reference to an object.
    pub fn get(&self, index: usize) -> Option<&T> {
        self.objects.get(index).and_then(|o| o.as_ref())
    }

    /// Get a mutable reference to an object.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.objects.get_mut(index).and_then(|o| o.as_mut())
    }

    /// Get the number of allocated objects.
    pub fn len(&self) -> usize {
        self.objects.iter().filter(|o| o.is_some()).count()
    }

    /// Check if the arena is empty.
    pub fn is_empty(&self) -> bool {
        self.objects.iter().all(|o| o.is_none())
    }

    /// Sweep and free all objects with refcount zero.
    pub fn sweep(&mut self) {
        let mut i = 0;
        while i < self.objects.len() {
            if self.objects[i].is_none() {
                i += 1;
                continue;
            }
            if self.refcounts[i] == 0 {
                self.objects[i] = None;
                self.refcounts[i] = 0;
            }
            i += 1;
        }
    }
}
