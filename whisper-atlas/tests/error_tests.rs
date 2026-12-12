#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_and_get_last_error() {
        let test_message = "An error occurred";
        set_last_error(test_message);
        assert_eq!(get_last_error(), test_message);
    }

    #[test]
    fn test_atlas_status_enum() {
        assert_eq!(AtlasStatus::Success as u32, 0);
        assert_eq!(AtlasStatus::Error as u32, 1);
        assert_eq!(AtlasStatus::NotFound as u32, 2);
        assert_eq!(AtlasStatus::Timeout as u32, 4);
        assert_eq!(AtlasStatus::PermissionDenied as u32, 5);
    }
}