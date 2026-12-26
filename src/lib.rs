pub mod amg;
pub mod element;
pub mod error;
pub mod export;
pub mod geometry;
pub mod json;
pub mod material;
pub mod math;
pub mod mesh;
pub mod mesher;
pub mod modal;
pub mod parallel;
pub mod render;
pub mod sparse;
pub mod structural;
pub mod thermal;
pub mod topopt;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
