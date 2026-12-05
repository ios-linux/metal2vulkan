//! Environment supplied by the test runner and by parent tests to their child processes.

pub(super) fn os_value(key: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(key)
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(super) fn value(key: &str) -> Result<String, std::env::VarError> {
    std::env::var(key)
}
