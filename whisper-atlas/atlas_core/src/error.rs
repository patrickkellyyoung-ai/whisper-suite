#[repr(C)]
pub enum AtlasStatus {
    Success = 0,
    Error = 1,
    NotFound = 2,
    Timeout = 4,
    PermissionDenied = 5,
    InvalidArgument = 3,
}

thread_local! {
    static LAST_ERROR: std::cell::RefCell<String> = std::cell::RefCell::new(String::new());
}

pub fn set_last_error(message: &str) {
    LAST_ERROR.with(|last_error| {
        *last_error.borrow_mut() = message.to_string();
    });
}

pub fn get_last_error() -> String {
    LAST_ERROR.with(|last_error| last_error.borrow().clone())
}