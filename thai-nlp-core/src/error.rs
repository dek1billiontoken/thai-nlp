//! Custom error types for `thai-nlp-core` (zero external dependencies).

use std::fmt;
use std::io;

/// Alias for `std::result::Result` using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Primary error type for Thai NLP operations.
#[derive(Debug)]
pub enum Error {
    /// I/O error encountered when reading dictionaries or text files.
    Io(io::Error),
    /// Input text or configuration is invalid.
    InvalidInput(String),
    /// Dictionary format or entry is malformed.
    InvalidDictionary {
        /// 1-based line number where the error occurred.
        line: usize,
        /// Human-readable reason.
        reason: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::InvalidDictionary { line, reason } => {
                write!(f, "invalid dictionary at line {line}: {reason}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidInput(_) | Self::InvalidDictionary { .. } => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as StdError;

    #[test]
    fn display_and_source_work_correctly() {
        let err = Error::InvalidDictionary {
            line: 42,
            reason: "empty word entry",
        };
        assert_eq!(
            err.to_string(),
            "invalid dictionary at line 42: empty word entry"
        );
        assert!(err.source().is_none());

        let io_err = Error::from(io::Error::new(io::ErrorKind::NotFound, "missing file"));
        assert!(io_err.to_string().contains("missing file"));
        assert!(io_err.source().is_some());
    }
}
