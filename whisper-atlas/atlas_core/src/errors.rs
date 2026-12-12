#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)] // shared error taxonomy for kernel modules; variants used as they land
pub enum AtlasError {
    InvalidTensorShape,
    UnsupportedDataType,
    InferenceFailed,
}

impl std::fmt::Display for AtlasError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl std::error::Error for AtlasError {}