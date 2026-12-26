#[cfg(target_arch = "wasm32")]
fn main() {
    whispernow_ui::report_crashes();
    dioxus::launch(whispernow_ui::app);
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {}
