use std::fmt;

pub type Result<T> = std::result::Result<T, VoigtError>;

#[derive(Debug, Clone)]
pub enum VoigtError {
    Io(String),
    Parse(String),
    Geometry(String),
    Mesh(String),
    SingularMatrix(String),
    SolverDiverged {
        iterations: usize,
        residual: f64,
        reason: String,
    },
    InvalidInput(String),
    MaterialNotFound(String),
}

impl VoigtError {
    #[inline(never)]
    pub fn inv(m: &str) -> Self {
        Self::InvalidInput(m.to_string())
    }
    #[inline(never)]
    pub fn parse(m: &str) -> Self {
        Self::Parse(m.to_string())
    }
    #[inline(never)]
    pub fn mesh(m: &str) -> Self {
        Self::Mesh(m.to_string())
    }
    #[inline(never)]
    pub fn geom(m: &str) -> Self {
        Self::Geometry(m.to_string())
    }
    #[inline(never)]
    pub fn sing(m: &str) -> Self {
        Self::SingularMatrix(m.to_string())
    }
}

impl fmt::Display for VoigtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VoigtError::Io(m) => write!(f, "I/O error: {m}"),
            VoigtError::Parse(m) => write!(f, "Parse error: {m}"),
            VoigtError::Geometry(m) => write!(f, "Geometry error: {m}"),
            VoigtError::Mesh(m) => write!(f, "Mesh error: {m}"),
            VoigtError::SingularMatrix(m) => write!(f, "Singular stiffness matrix: {m}"),
            VoigtError::SolverDiverged {
                iterations,
                residual,
                reason,
            } => write!(
                f,
                "Solver diverged after {iterations} iterations (residual={residual:.3e}): {reason}"
            ),
            VoigtError::InvalidInput(m) => write!(f, "Invalid input: {m}"),
            VoigtError::MaterialNotFound(m) => write!(f, "Material not found: {m}"),
        }
    }
}

impl std::error::Error for VoigtError {}

impl From<std::io::Error> for VoigtError {
    fn from(e: std::io::Error) -> Self {
        VoigtError::Io(e.to_string())
    }
}
