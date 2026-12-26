use std::env;
use std::process;

use voigt::material::builtin_materials;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    match cmd {
        "--version" | "-V" | "version" => {
            println!("voigt {}", voigt::VERSION);
        }
        "materials" => {
            println!(
                "{:<12} {:<38} {:>9} {:>9} {:>8} {:>9}",
                "ID", "Name", "E (GPa)", "Sy (MPa)", "rho", "k (W/mK)"
            );
            for m in builtin_materials() {
                println!(
                    "{:<12} {:<38} {:>9.1} {:>9.1} {:>8.0} {:>9.2}",
                    m.id,
                    m.name,
                    m.youngs_modulus * 1e-9,
                    m.yield_strength * 1e-6,
                    m.density,
                    m.thermal_conductivity
                );
            }
        }
        "help" | "--help" | "-h" => {
            println!("Voigt {} — Pure-Rust AI-Native Headless 3D FEA Engine", voigt::VERSION);
            println!("Usage: voigt <command> [options]");
            println!("Commands:");
            println!("  materials    List built-in engineering materials");
            println!("  version      Print Voigt version");
            println!("  help         Show this help message");
        }
        other => {
            eprintln!("Unknown command: {other}");
            process::exit(2);
        }
    }
}
