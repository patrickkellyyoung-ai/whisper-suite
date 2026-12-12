//! ATLAS-101: runtime tensor descriptor, row-major stride layout, contiguity
//! checking, and zero-copy view slicing.
//!
//! `lib.rs` already defines `TensorDescriptor` (name/dtype/shape/byte range).
//! What was missing is the arithmetic that turns a shape into strides, answers
//! "is this view contiguous?", and produces sub-views without copying bytes.
//! This module supplies that, and stays independent of any format parser: a
//! view borrows a byte slice plus a `Layout`, so it works for GGUF, Safetensors
//! or a freshly computed buffer alike.
//!
//! Model
//! -----
//! * `Layout` is a shape plus element strides, row-major by default.
//! * A view is `(&[u8], Layout, DType, element offset)`. Slicing never copies:
//!   it narrows the shape, offsets the element index, and leaves the strides
//!   alone - which is exactly why a column slice of a row-major matrix is a
//!   legal but non-contiguous view.
//! * Every index path is bounds-checked and returns `LayoutError`, never a
//!   panic, because these calls sit on the path from untrusted model files.

use core::fmt;

use crate::DType;

/// Something wrong with a shape, stride list, slice range, or index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    /// `shape` and `strides` had different lengths.
    RankMismatch { shape: usize, strides: usize },
    /// An index had the wrong number of components.
    IndexRank { expected: usize, got: usize },
    /// An index component was outside the extent of its axis.
    IndexOutOfBounds { axis: usize, index: usize, extent: usize },
    /// A slice range was reversed or past the end of its axis.
    BadSliceRange { axis: usize, start: usize, end: usize, extent: usize },
    /// The axis does not exist in this layout.
    AxisOutOfRange { axis: usize, rank: usize },
    /// The two axes were the same, or one of them does not exist.
    BadTranspose { dim0: usize, dim1: usize, rank: usize },
    /// A buffer was too small for the layout it was asked to back.
    BufferTooSmall { needed: usize, got: usize },
    /// Reading an element of a non-contiguous view as a flat slice.
    NotContiguous,
    /// The element type does not have a plain scalar size (block-quantised).
    NotScalar(DType),
    /// The dtype's block size does not divide this many elements.
    RaggedBlockCount { numel: usize, block: usize },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutError::RankMismatch { shape, strides } => {
                write!(f, "rank mismatch: {shape} shape dims vs {strides} strides")
            }
            LayoutError::IndexRank { expected, got } => {
                write!(f, "index has {got} components, layout rank is {expected}")
            }
            LayoutError::IndexOutOfBounds { axis, index, extent } => {
                write!(f, "index {index} out of bounds for axis {axis} of extent {extent}")
            }
            LayoutError::BadSliceRange { axis, start, end, extent } => write!(
                f,
                "slice {start}..{end} invalid for axis {axis} of extent {extent}"
            ),
            LayoutError::AxisOutOfRange { axis, rank } => {
                write!(f, "axis {axis} out of range for rank {rank}")
            }
            LayoutError::BadTranspose { dim0, dim1, rank } => {
                write!(f, "cannot transpose dims {dim0} and {dim1} of a rank-{rank} layout")
            }
            LayoutError::BufferTooSmall { needed, got } => {
                write!(f, "buffer holds {got} bytes, layout needs {needed}")
            }
            LayoutError::NotContiguous => write!(f, "view is not contiguous"),
            LayoutError::NotScalar(dtype) => {
                write!(f, "{dtype:?} is block-quantised, not a scalar dtype")
            }
            LayoutError::RaggedBlockCount { numel, block } => {
                write!(f, "{numel} elements is not a multiple of block size {block}")
            }
        }
    }
}

impl std::error::Error for LayoutError {}

/// Bytes a dtype occupies for `numel` elements, or why that is undefined.
pub fn dtype_nbytes(dtype: DType, numel: usize) -> Result<usize, LayoutError> {
    let (block, block_bytes) = match dtype {
        DType::F32 => return Ok(numel * 4),
        DType::F16 | DType::BF16 => return Ok(numel * 2),
        DType::I8 => return Ok(numel),
        DType::Q8_0 => (32, 34),
        DType::Q4_0 => (32, 18),
    };
    if numel % block != 0 {
        return Err(LayoutError::RaggedBlockCount { numel, block });
    }
    Ok((numel / block) * block_bytes)
}

/// Shape plus element strides. Row-major (`C` order) unless built otherwise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Layout {
    /// Row-major layout for `shape`; strides in elements.
    pub fn contiguous(shape: &[usize]) -> Layout {
        let mut strides = vec![0usize; shape.len()];
        let mut acc = 1usize;
        for axis in (0..shape.len()).rev() {
            strides[axis] = acc;
            acc *= shape[axis];
        }
        Layout { shape: shape.to_vec(), strides }
    }

    /// Explicit strides (elements), validated for equal rank.
    pub fn from_strides(shape: &[usize], strides: &[usize]) -> Result<Layout, LayoutError> {
        if shape.len() != strides.len() {
            return Err(LayoutError::RankMismatch { shape: shape.len(), strides: strides.len() });
        }
        Ok(Layout { shape: shape.to_vec(), strides: strides.to_vec() })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// True when the elements are laid out with no gaps in row-major order.
    ///
    /// Axes of extent 0 or 1 cannot introduce a gap, so their stride is not
    /// inspected - the same rule PyTorch and NumPy use.
    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1usize;
        for axis in (0..self.rank()).rev() {
            if self.shape[axis] > 1 {
                if self.strides[axis] != expected {
                    return false;
                }
                expected *= self.shape[axis];
            }
        }
        true
    }

    fn check_index(&self, index: &[usize]) -> Result<(), LayoutError> {
        if index.len() != self.rank() {
            return Err(LayoutError::IndexRank { expected: self.rank(), got: index.len() });
        }
        for (axis, (&i, &extent)) in index.iter().zip(self.shape.iter()).enumerate() {
            if i >= extent {
                return Err(LayoutError::IndexOutOfBounds { axis, index: i, extent });
            }
        }
        Ok(())
    }

    /// Row-major element offset of `index`, bounds-checked.
    pub fn offset(&self, index: &[usize]) -> Result<usize, LayoutError> {
        self.check_index(index)?;
        Ok(index.iter().zip(self.strides.iter()).map(|(&i, &s)| i * s).sum())
    }

    /// Offset of the first element after the last one, as a span length.
    pub fn span(&self) -> usize {
        if self.numel() == 0 {
            return 0;
        }
        let last: usize = self
            .shape
            .iter()
            .zip(self.strides.iter())
            .map(|(&d, &s)| (d - 1) * s)
            .sum();
        last + 1
    }

    /// Shape-only slice: axis `axis` narrowed to `start..end`, strides kept.
    pub fn sliced(&self, axis: usize, start: usize, end: usize) -> Result<Layout, LayoutError> {
        if axis >= self.rank() {
            return Err(LayoutError::AxisOutOfRange { axis, rank: self.rank() });
        }
        let extent = self.shape[axis];
        if start > end || end > extent {
            return Err(LayoutError::BadSliceRange { axis, start, end, extent });
        }
        let mut shape = self.shape.clone();
        shape[axis] = end - start;
        Layout::from_strides(&shape, &self.strides)
    }

    /// Element offset added by starting a slice at `start` on `axis`.
    pub fn slice_offset(&self, axis: usize, start: usize) -> Result<usize, LayoutError> {
        if axis >= self.rank() {
            return Err(LayoutError::AxisOutOfRange { axis, rank: self.rank() });
        }
        if start > self.shape[axis] {
            return Err(LayoutError::BadSliceRange {
                axis,
                start,
                end: start,
                extent: self.shape[axis],
            });
        }
        Ok(start * self.strides[axis])
    }

    /// Swap two axes; strides swap with them, so the data does not move.
    pub fn transposed(&self, dim0: usize, dim1: usize) -> Result<Layout, LayoutError> {
        if dim0 == dim1 || dim0 >= self.rank() || dim1 >= self.rank() {
            return Err(LayoutError::BadTranspose { dim0, dim1, rank: self.rank() });
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Layout::from_strides(&shape, &strides)
    }

    /// Same shape with strides that make it contiguous (a relayout, not a copy).
    pub fn to_contiguous_layout(&self) -> Layout {
        Layout::contiguous(&self.shape)
    }
}

/// A borrowed, typed window onto bytes: zero-copy, slicable, stride-aware.
#[derive(Debug, Clone)]
pub struct TensorView<'a> {
    bytes: &'a [u8],
    layout: Layout,
    dtype: DType,
    /// Element offset of this view's origin inside `bytes`.
    elem_offset: usize,
}

impl<'a> TensorView<'a> {
    /// Back a view with bytes; the buffer must cover the layout's span.
    pub fn new(bytes: &'a [u8], layout: Layout, dtype: DType) -> Result<Self, LayoutError> {
        let needed = dtype_nbytes(dtype, layout.span())?;
        if bytes.len() < needed {
            return Err(LayoutError::BufferTooSmall { needed, got: bytes.len() });
        }
        Ok(TensorView { bytes, layout, dtype, elem_offset: 0 })
    }

    /// Contiguous view over `bytes` for `shape`, checking the byte length.
    pub fn contiguous(bytes: &'a [u8], shape: &[usize], dtype: DType) -> Result<Self, LayoutError> {
        TensorView::new(bytes, Layout::contiguous(shape), dtype)
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    pub fn strides(&self) -> &[usize] {
        self.layout.strides()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    pub fn is_contiguous(&self) -> bool {
        // A non-zero origin does not break contiguity; the view's own span does.
        self.layout.is_contiguous()
    }

    /// Narrow axis `axis` to `start..end`. Borrows the same bytes.
    pub fn slice(&self, axis: usize, start: usize, end: usize) -> Result<TensorView<'a>, LayoutError> {
        let layout = self.layout.sliced(axis, start, end)?;
        let delta = self.layout.slice_offset(axis, start)?;
        Ok(TensorView {
            bytes: self.bytes,
            layout,
            dtype: self.dtype,
            elem_offset: self.elem_offset + delta,
        })
    }

    /// Swap two axes without moving bytes.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<TensorView<'a>, LayoutError> {
        let layout = self.layout.transposed(dim0, dim1)?;
        Ok(TensorView { bytes: self.bytes, layout, dtype: self.dtype, elem_offset: self.elem_offset })
    }

    /// Absolute element offset of `index` inside the underlying buffer.
    pub fn element_offset(&self, index: &[usize]) -> Result<usize, LayoutError> {
        Ok(self.elem_offset + self.layout.offset(index)?)
    }

    /// Read one `f32` element, honouring strides. Only F32 is readable here.
    pub fn get_f32(&self, index: &[usize]) -> Result<f32, LayoutError> {
        if self.dtype != DType::F32 {
            return Err(LayoutError::NotScalar(self.dtype));
        }
        let elem = self.element_offset(index)?;
        let start = elem * 4;
        let raw = &self.bytes[start..start + 4];
        Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    /// Flat `f32` copy of a contiguous F32 view in view order.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, LayoutError> {
        if self.dtype != DType::F32 {
            return Err(LayoutError::NotScalar(self.dtype));
        }
        if !self.is_contiguous() {
            return Err(LayoutError::NotContiguous);
        }
        let mut out = Vec::with_capacity(self.numel());
        let mut elem = self.elem_offset;
        for _ in 0..self.numel() {
            let start = elem * 4;
            let raw = &self.bytes[start..start + 4];
            out.push(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
            elem += 1;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_le(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn contiguous_strides_are_row_major() {
        let l = Layout::contiguous(&[2, 3, 4]);
        assert_eq!(l.strides(), &[12, 4, 1]);
        assert_eq!(l.numel(), 24);
        assert_eq!(l.span(), 24);
        assert!(l.is_contiguous());

        let flat = Layout::contiguous(&[7]);
        assert_eq!(flat.strides(), &[1]);

        let scalar = Layout::contiguous(&[]);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.span(), 1);
        assert!(scalar.is_contiguous());
    }

    #[test]
    fn offsets_match_index_arithmetic_and_are_bounds_checked() {
        let l = Layout::contiguous(&[2, 3, 4]);
        assert_eq!(l.offset(&[0, 0, 0]), Ok(0));
        assert_eq!(l.offset(&[1, 2, 3]), Ok(1 * 12 + 2 * 4 + 3));
        assert_eq!(
            l.offset(&[0, 3, 0]),
            Err(LayoutError::IndexOutOfBounds { axis: 1, index: 3, extent: 3 })
        );
        assert_eq!(l.offset(&[0, 0]), Err(LayoutError::IndexRank { expected: 3, got: 2 }));
    }

    #[test]
    fn rank_mismatch_is_rejected() {
        assert_eq!(
            Layout::from_strides(&[2, 2], &[1]),
            Err(LayoutError::RankMismatch { shape: 2, strides: 1 })
        );
    }

    #[test]
    fn contiguity_ignores_unit_axes_but_catches_gaps() {
        // A 1x5 matrix with an odd stride on the size-1 axis is still contiguous.
        let unit_axis = Layout::from_strides(&[1, 5], &[99, 1]).unwrap();
        assert!(unit_axis.is_contiguous());

        // Transposing a 2x3 gives strides [1, 3]: legal, non-contiguous.
        let t = Layout::contiguous(&[2, 3]).transposed(0, 1).unwrap();
        assert_eq!(t.shape(), &[3, 2]);
        assert_eq!(t.strides(), &[1, 3]);
        assert!(!t.is_contiguous());

        // A padded row stride is non-contiguous too.
        assert!(!Layout::from_strides(&[2, 3], &[4, 1]).unwrap().is_contiguous());

        assert_eq!(
            Layout::contiguous(&[2]).transposed(0, 0),
            Err(LayoutError::BadTranspose { dim0: 0, dim1: 0, rank: 1 })
        );
        assert_eq!(
            Layout::contiguous(&[2]).transposed(0, 1),
            Err(LayoutError::BadTranspose { dim0: 0, dim1: 1, rank: 1 })
        );
    }

    #[test]
    fn row_slice_stays_contiguous_and_reads_right_values() {
        // 3x4 row-major buffer holding 0..11.
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let bytes = f32_le(&data);
        let full = TensorView::contiguous(&bytes, &[3, 4], DType::F32).unwrap();

        let rows = full.slice(0, 1, 3).unwrap();
        assert_eq!(rows.shape(), &[2, 4]);
        assert!(rows.is_contiguous());
        assert_eq!(rows.to_f32_vec().unwrap(), vec![4., 5., 6., 7., 8., 9., 10., 11.]);
        assert_eq!(rows.get_f32(&[0, 0]).unwrap(), 4.0);
        assert_eq!(rows.get_f32(&[1, 3]).unwrap(), 11.0);
    }

    #[test]
    fn column_slice_is_a_non_contiguous_view_of_the_same_bytes() {
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let bytes = f32_le(&data);
        let full = TensorView::contiguous(&bytes, &[3, 4], DType::F32).unwrap();

        let cols = full.slice(1, 1, 3).unwrap();
        assert_eq!(cols.shape(), &[3, 2]);
        assert!(!cols.is_contiguous());
        assert_eq!(
            cols.to_f32_vec(),
            Err(LayoutError::NotContiguous),
            "a strided view must not pretend to be flat"
        );
        // ...but element reads still land on the right values through strides.
        assert_eq!(cols.get_f32(&[0, 0]).unwrap(), 1.0);
        assert_eq!(cols.get_f32(&[1, 0]).unwrap(), 5.0);
        assert_eq!(cols.get_f32(&[2, 1]).unwrap(), 10.0);
        // Same underlying bytes: no copy was made.
        assert_eq!(cols.element_offset(&[0, 0]).unwrap(), 1);
        // origin 1 + row 2 (stride 4) + col 1 (stride 1) == the source's (2, 2) slot.
        assert_eq!(cols.element_offset(&[2, 1]).unwrap(), 10);
    }

    #[test]
    fn transposed_view_reads_transposed_order() {
        let data: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let bytes = f32_le(&data);
        let m = TensorView::contiguous(&bytes, &[2, 3], DType::F32).unwrap();
        let t = m.transpose(0, 1).unwrap();
        assert_eq!(t.shape(), &[3, 2]);
        assert_eq!(t.strides(), &[1, 3]);
        assert!(!t.is_contiguous());
        // Row 0 of the transpose is column 0 of the original: 0, 3.
        assert_eq!(t.get_f32(&[0, 0]).unwrap(), 0.0);
        assert_eq!(t.get_f32(&[0, 1]).unwrap(), 3.0);
        assert_eq!(t.get_f32(&[2, 1]).unwrap(), 5.0);
    }

    #[test]
    fn slice_ranges_are_validated() {
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let bytes = f32_le(&data);
        let v = TensorView::contiguous(&bytes, &[3, 4], DType::F32).unwrap();
        assert_eq!(v.slice(0, 2, 1).unwrap_err(), LayoutError::BadSliceRange { axis: 0, start: 2, end: 1, extent: 3 });
        assert_eq!(v.slice(1, 0, 5).unwrap_err(), LayoutError::BadSliceRange { axis: 1, start: 0, end: 5, extent: 4 });
        assert_eq!(v.slice(2, 0, 1).unwrap_err(), LayoutError::AxisOutOfRange { axis: 2, rank: 2 });
        assert_eq!(v.slice(0, 3, 3).unwrap().numel(), 0);
    }

    #[test]
    fn buffers_are_size_checked_for_dtype() {
        let bytes = vec![0u8; 10];
        assert_eq!(
            TensorView::contiguous(&bytes, &[2, 2], DType::F32).unwrap_err(),
            LayoutError::BufferTooSmall { needed: 16, got: 10 }
        );
        // F16 packs two bytes per element: the same 10 bytes fit 5 elements.
        assert!(TensorView::contiguous(&bytes, &[5], DType::F16).is_ok());
    }

    #[test]
    fn quantised_dtypes_report_block_sizes() {
        assert_eq!(dtype_nbytes(DType::F32, 6), Ok(24));
        assert_eq!(dtype_nbytes(DType::BF16, 6), Ok(12));
        assert_eq!(dtype_nbytes(DType::I8, 6), Ok(6));
        assert_eq!(dtype_nbytes(DType::Q8_0, 64), Ok(68));
        assert_eq!(dtype_nbytes(DType::Q4_0, 64), Ok(36));
        assert_eq!(
            dtype_nbytes(DType::Q8_0, 33),
            Err(LayoutError::RaggedBlockCount { numel: 33, block: 32 })
        );
    }

    #[test]
    fn block_quantised_views_are_not_scalar_readable() {
        let bytes = vec![0u8; 68];
        let v = TensorView::contiguous(&bytes, &[2, 32], DType::Q8_0).unwrap();
        assert_eq!(v.get_f32(&[0, 0]), Err(LayoutError::NotScalar(DType::Q8_0)));
        assert_eq!(v.to_f32_vec(), Err(LayoutError::NotScalar(DType::Q8_0)));
    }

    #[test]
    fn contiguity_of_an_offset_view_is_decided_by_its_own_layout() {
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let bytes = f32_le(&data);
        let full = TensorView::contiguous(&bytes, &[3, 4], DType::F32).unwrap();
        let tail = full.slice(0, 1, 3).unwrap().slice(1, 2, 4).unwrap();
        assert_eq!(tail.shape(), &[2, 2]);
        assert!(!tail.is_contiguous());
        assert_eq!(tail.get_f32(&[0, 0]).unwrap(), 6.0);
        assert_eq!(tail.get_f32(&[1, 1]).unwrap(), 11.0);
        assert_eq!(tail.layout().to_contiguous_layout().strides(), &[2, 1]);
    }
}
