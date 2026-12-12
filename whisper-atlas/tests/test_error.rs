#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_and_get_last_error() {
        set_last_error("An error occurred");
        assert_eq!(get_last_error(), "An error occurred");
    }

    #[test]
    fn test_enum_variants() {
        assert_eq!(AtlasStatus::Success as u32, 0);
        assert_eq!(AtlasStatus::Error as u32, 1);
        assert_eq!(AtlasStatus::NotFound as u32, 2);
        assert_eq!(AtlasStatus::InvalidArgument as u32, 3);
    }
}