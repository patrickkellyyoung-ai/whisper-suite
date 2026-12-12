//! Read-only OS file mapping. Windows uses CreateFileMappingW and MapViewOfFile.
//! Unix uses mmap. Drop unmaps the view and closes the mapping handle.

use std::fs::File;
use std::io;
use std::path::Path;
use std::ptr;

pub struct MmapFile {
    _file: File,
    view: *mut u8,
    len: usize,
    mapping: *mut std::ffi::c_void,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let len_u64 = file.metadata()?.len();
        if len_u64 > isize::MAX as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "file too large to map"));
        }
        let len = len_u64 as usize;
        if len == 0 {
            return Ok(Self {
                _file: file,
                view: ptr::null_mut(),
                len: 0,
                mapping: ptr::null_mut(),
            });
        }
        map_readonly(file, len)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.view, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        unsafe { unmap(self.view, self.len, self.mapping) }
    }
}

#[cfg(windows)]
fn map_readonly(file: File, len: usize) -> io::Result<MmapFile> {
    use std::os::windows::io::AsRawHandle;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;
    let handle = file.as_raw_handle();
    let mapping = unsafe {
        CreateFileMappingW(
            handle,
            ptr::null_mut(),
            PAGE_READONLY,
            0,
            0,
            ptr::null(),
        )
    };
    if mapping.is_null() {
        return Err(io::Error::last_os_error());
    }
    let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
    if view.is_null() {
        unsafe { CloseHandle(mapping) };
        return Err(io::Error::last_os_error());
    }
    Ok(MmapFile {
        _file: file,
        view: view as *mut u8,
        len,
        mapping,
    })
}

#[cfg(windows)]
unsafe fn unmap(view: *mut u8, _len: usize, mapping: *mut std::ffi::c_void) {
    if !view.is_null() {
        UnmapViewOfFile(view as *mut std::ffi::c_void);
    }
    if !mapping.is_null() {
        CloseHandle(mapping);
    }
}

#[cfg(windows)]
extern "system" {
    fn CreateFileMappingW(
        hfile: *mut std::ffi::c_void,
        attrs: *mut std::ffi::c_void,
        protect: u32,
        max_high: u32,
        max_low: u32,
        name: *const u16,
    ) -> *mut std::ffi::c_void;
    fn MapViewOfFile(
        mapping: *mut std::ffi::c_void,
        access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes: usize,
    ) -> *mut std::ffi::c_void;
    fn UnmapViewOfFile(view: *mut std::ffi::c_void) -> i32;
    fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
}

#[cfg(unix)]
fn map_readonly(file: File, len: usize) -> io::Result<MmapFile> {
    use std::os::unix::io::AsRawFd;
    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    let fd = file.as_raw_fd();
    let view = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
    if view == libc_map_failed() {
        return Err(io::Error::last_os_error());
    }
    Ok(MmapFile {
        _file: file,
        view: view as *mut u8,
        len,
        mapping: ptr::null_mut(),
    })
}

#[cfg(unix)]
fn libc_map_failed() -> *mut std::ffi::c_void {
    usize::MAX as *mut std::ffi::c_void
}

#[cfg(unix)]
unsafe fn unmap(view: *mut u8, len: usize, _mapping: *mut std::ffi::c_void) {
    if !view.is_null() && len > 0 {
        munmap(view as *mut std::ffi::c_void, len);
    }
}

#[cfg(unix)]
extern "system" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    #[test]
    fn maps_golden_gguf_readonly() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("fixtures")
            .join("golden_llama_tiny")
            .join("model_f32.gguf");
        let mapped = MmapFile::open(&path).expect("map golden gguf");
        assert!(mapped.len() >= 4, "golden file is readable");
        assert_eq!(&mapped.as_slice()[..4], b"GGUF");
        let len = mapped.len();
        drop(mapped);
        let again = MmapFile::open(&path).expect("remap after drop");
        assert_eq!(again.len(), len);
    }

    #[test]
    fn maps_temp_bytes_and_empty() {
        let dir = std::env::temp_dir().join(format!("atlas_mmap_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("sample.bin");
        {
            let mut out = std::fs::File::create(&file).unwrap();
            out.write_all(b"GGUF-demo").unwrap();
        }
        let mapped = MmapFile::open(&file).unwrap();
        assert_eq!(mapped.as_slice(), b"GGUF-demo");
        drop(mapped);
        let empty = dir.join("empty.bin");
        std::fs::File::create(&empty).unwrap();
        let mapped_empty = MmapFile::open(&empty).unwrap();
        assert!(mapped_empty.is_empty());
        assert!(mapped_empty.as_slice().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
