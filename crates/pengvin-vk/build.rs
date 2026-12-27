#[path = "../pengvin-shader/glsl.rs"]
mod glsl;

macro_rules! retile {
    ($($dim:ident => $image:ident),+; $($elem:ident => $bytes:literal),+) => {
        fn retile(jobs: &mut Vec<glsl::Job<'_>>) {
            let source = "src/vk/retile.comp";
            println!("cargo:rerun-if-changed={source}");
            let dimensions = [$( (stringify!($dim), stringify!($image)), )+ ("MULTI", "uimage2D")];
            for (dim, image) in dimensions {
                for bytes in [$($bytes),+] {
                    jobs.push(Box::new(move || {
                        let defines = [
                            &*format!("-D{dim}"),
                            &*format!("-DIMAGE={image}"),
                            &*format!("-DBYTES={bytes}"),
                            &*format!("-DHALF_BITS={HALF_BITS}"),
                            &*format!("-DMIPS={MULTI_MAX_MIPS}"),
                        ];
                        glsl::compile(&format!("{dim}_{bytes}"), source, &["--target-env", "spirv1.5"], &defines);
                    }));
                }
            }
        }
    };
}

include!("src/vk/retile/variants.rs");

fn main() {
    let mut jobs = Vec::new();
    retile(&mut jobs);
    println!("cargo:rerun-if-changed=src/vk/compose/pq.glsl");
    println!("cargo:rerun-if-changed=src/vk/compose/colour.glsl");
    let mut shader = |name: &str, source: &str, defines: &[&str]| {
        let (name, source) = (name.to_owned(), format!("src/vk/{source}"));
        let defines: Vec<String> = defines.iter().map(|define| define.to_string()).collect();
        println!("cargo:rerun-if-changed={source}");
        jobs.push(Box::new(move || {
            let defines: Vec<&str> = defines.iter().map(String::as_str).collect();
            let args = ["--target-env", "spirv1.5", "-Os"];
            glsl::compile(&name, &source, &args, &defines);
        }));
    };
    shader("neural_input", "dlssnr/hdr.comp", &[]);
    shader("neural_restore", "dlssnr/hdr.comp", &["-DRESTORE"]);
    shader("flow", "dlssg/xefg/flow.comp", &[]);
    shader("edge_guard", "dlssg/edge_guard.comp", &[]);
    shader("rain", "dlssg/rain.comp", &[]);
    // Built without -Os: its float steps must reach the driver exactly as written, so nothing folds or reorders them first.
    let mod_layer = "src/hud/mod_layer.comp";
    println!("cargo:rerun-if-changed={mod_layer}");
    shader("quad", "compose/quad.vert", &[]);
    shader("warp_vertex", "compose/quad.vert", &["-DWARP"]);
    shader("warp", "compose/warp.frag", &[]);
    shader("warp_hdr", "compose/warp.frag", &["-DHDR"]);
    shader("warp_pq", "compose/warp.frag", &["-DHDR", "-DPACED"]);
    shader("cut_vertex", "compose/quad.vert", &["-DCUT"]);
    shader("cut_pixel", "compose/pixel.frag", &["-DCUT"]);
    shader("unchanged", "compose/pixel.frag", &[]);
    shader("depth_plane", "planes.frag", &["-DDEPTH"]);
    shader("stencil_plane", "planes.frag", &[]);
    shader("combine", "compose/pixel.frag", &["-DCOMBINE"]);
    shader("stack_hdr", "compose/plane.frag", &["-DTAPS=1", "-DSTACK"]);
    shader("combine_hdr", "compose/pixel.frag", &["-DCOMBINE", "-DHDR"]);
    shader("combine_comp", "compose/combine.comp", &[]);
    shader("combine_comp_hdr", "compose/combine.comp", &["-DHDR"]);
    shader("combine_comp_swap", "compose/combine.comp", &["-DSWAP"]);
    shader("swap_comp", "compose/combine.comp", &["-DSWAP", "-DBARE"]);
    for taps in -1..=5 {
        shader(&format!("plane{taps}"), "compose/plane.frag", &[&format!("-DTAPS={taps}")]);
    }
    jobs.push(Box::new(move || {
        glsl::compile("mod_layer", mod_layer, &["--target-env", "spirv1.5"], &[]);
    }));
    glsl::run(jobs);
}
