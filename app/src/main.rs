//! Interactive viewer for temporal pyramids of gridded time series: a spectrogram linked to a map with one selected area. Reads data exported by pipelines/export/.
mod app;
mod data;
mod pyramid;
mod view;
mod work;

use app::App;
use eframe::egui;

const USAGE: &str = "usage: pyramid-viewer <dataset folder>\n\nOpens the dataset in <dataset folder>: the folder holding manifest.json and the exported data (see app/README.md).\n  -h, --help   show this message";

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let [dir] = args.as_slice() else {
        anyhow::bail!("{USAGE}");
    };
    let dir = std::path::PathBuf::from(dir);
    anyhow::ensure!(dir.join("manifest.json").exists(), "no manifest.json in {} (run the exporter, see app/README.md)", dir.display());
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1500.0, 960.0]).with_title("Temporal pyramid viewer"),
        ..Default::default()
    };
    eframe::run_native("pyramid-viewer", opts, Box::new(|cc| {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        cc.egui_ctx.all_styles_mut(|s| s.interaction.tooltip_delay = 0.0);
        Ok(Box::new(App::new(&cc.egui_ctx, dir).map_err(|e| e.to_string())?))
    }))
    .map_err(|e| anyhow::anyhow!("{e}"))
}

