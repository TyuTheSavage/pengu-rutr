use std::path::Path;
use std::rc::Rc;

use i_slint_compiler::builtin_functions::BuiltinFunction;
use i_slint_compiler::generator::{OutputFormat, rust_live_preview};
use i_slint_compiler::llr::{Expression, lower_to_item_tree::lower_to_item_tree, serialize};
use i_slint_compiler::source_path::SourcePath;
use i_slint_compiler::{
    CompilerConfiguration, EmbedResourcesKind, compile_syntax_node, diagnostics::BuildDiagnostics,
    parser,
};

fn data_uri(url: &url::Url) -> Option<url::Url> {
    if url.scheme() != "file" {
        return None;
    }
    let path = url.to_file_path().unwrap();
    let kind = match path.extension()?.to_str()? {
        "svg" => "svg+xml",
        "png" => "png",
        "jpg" => "jpeg",
        other => panic!("{}: unknown picture type {other}", path.display()),
    };
    println!("cargo:rerun-if-changed={}", path.display());
    let bytes = std::fs::read(&path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let data = data_encoding::BASE64.encode(&bytes);
    Some(url::Url::parse(&format!("data:image/{kind};base64,{data}")).unwrap())
}

pub fn compile(source: &Path, out: &Path) {
    let mut config = CompilerConfiguration::new(OutputFormat::Interpreter);
    config.style = Some("fluent-dark".into());
    config.inline_all_elements = false;
    config.embed_resources = EmbedResourcesKind::Nothing;
    config.resource_url_mapper = Some(Rc::new(|url| {
        let mapped = data_uri(url);
        Box::pin(async move { mapped })
    }));
    println!("cargo:rerun-if-changed={}", source.display());
    let mut diagnostics = BuildDiagnostics::default();
    let text = std::fs::read_to_string(source).unwrap();
    let syntax = parser::parse(text, Some(SourcePath::new(source)), &mut diagnostics);
    let (document, mut diagnostics, loader) =
        spin_on::spin_on(compile_syntax_node(syntax, diagnostics, config));
    diagnostics.remove_infos();
    for file in diagnostics
        .all_loaded_files
        .iter()
        .filter_map(|file| file.as_native_path())
    {
        if file.is_absolute() {
            println!("cargo:rerun-if-changed={}", file.display());
        }
    }
    if diagnostics.has_errors() {
        diagnostics.print();
        panic!("the interface does not compile");
    }
    for warning in diagnostics
        .diagnostics_as_string()
        .lines()
        .filter(|line| !line.is_empty())
    {
        println!("cargo:warning={warning}");
    }

    let unit = lower_to_item_tree(&document, &loader.compiler_config);
    let mut fonts = Vec::new();
    unit.for_each_expression(&mut |expression, _| {
        expression
            .borrow_mut()
            .visit_recursive_mut(&mut |expression| {
                if let Expression::BuiltinFunctionCall {
                    function: BuiltinFunction::RegisterCustomFontByPath,
                    arguments,
                    ..
                } = expression
                {
                    let [Expression::StringLiteral(path)] = arguments.as_slice() else {
                        panic!("a font without a path")
                    };
                    if !fonts.contains(path) {
                        fonts.push(path.clone());
                    }
                    *expression = Expression::CodeBlock(Vec::new());
                }
            });
    });
    std::fs::write(out.join("interface"), serialize::to_bytes(&unit).unwrap()).unwrap();
    for font in &fonts {
        println!("cargo:rerun-if-changed={font}");
    }
    let fonts: String = fonts
        .iter()
        .map(|path| format!("include_bytes!({:?}),", path.as_str()))
        .collect();
    std::fs::write(out.join("fonts.rs"), format!("&[{fonts}]")).unwrap();

    let types = rust_live_preview::generate(&document, &loader.compiler_config).unwrap();
    std::fs::write(
        out.join("interface.rs"),
        types
            .to_string()
            .replace("sp :: live_preview", "crate :: interface"),
    )
    .unwrap();
}
