#![forbid(unsafe_code)]

pub mod amg;
pub mod audit;
pub mod dsl;
pub mod dynamics;
pub mod element;
pub mod error;
pub mod export;
pub mod font;
pub mod geometry;
pub mod harmonic;
pub mod json;
pub mod material;
pub mod math;
pub mod mcp;
pub mod mesh;
pub mod mesher;
pub mod modal;
pub mod nonlinear;
pub mod parallel;
pub mod piezo;
pub mod plastic;
pub mod random_vib;
pub mod render;
pub mod report_gfx;
pub mod sparse;
pub mod step_io;
pub mod structural;
pub mod thermal;
pub mod topopt;
pub mod wasm_api;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
