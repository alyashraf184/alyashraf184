//! Draws the profile koi with git-koi, but never lets it rest or hover:
//! quiet days and surface feeding become an everyday cruise. Darting stays.
//!
//! Usage: koi-swim LOGIN OUTPUT_DIR [BODY]

use std::{env, error::Error, fs, path::PathBuf};

use git_koi::behavior::{Behavior, select_behavior};
use git_koi::coat::KoiBody;
use git_koi::collect::{GhCli, collect_account_snapshot};
use git_koi::koi::derive_koi_development;
use git_koi::output::{ExportScale, encode_gif_scaled, encode_png_scaled};
use git_koi::pond::PondSize;
use git_koi::render::{SwimLoop, render_koi_in};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [login, output_dir, rest @ ..] = args.as_slice() else {
        return Err("usage: koi-swim LOGIN OUTPUT_DIR [BODY]".into());
    };
    let koi_body: KoiBody = match rest.first() {
        Some(body) => body.parse().map_err(|_| format!("unknown body {body}"))?,
        None => KoiBody::White,
    };

    let today = chrono::Utc::now().date_naive();
    let snapshot = collect_account_snapshot(&GhCli, login, today).map_err(|e| e.to_string())?;
    let development = derive_koi_development(&snapshot).map_err(|e| e.to_string())?;

    let chosen = select_behavior(&development);
    let behavior = match chosen {
        Behavior::Dart => Behavior::Dart,
        _ => Behavior::Cruise,
    };

    let pond = PondSize::default();
    let scale = ExportScale::new(2).map_err(|e| e.to_string())?;
    let swim_loop = SwimLoop::new(&development, koi_body, behavior, pond);
    let frames = (0..swim_loop.frame_count()).map(|i| swim_loop.render_frame(i));
    let gif = encode_gif_scaled(frames, scale).map_err(|e| e.to_string())?;
    let png = encode_png_scaled(&render_koi_in(&development, koi_body, pond), scale)?;

    let dir = PathBuf::from(output_dir);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("koi.gif"), gif)?;
    fs::write(dir.join("koi.png"), png)?;
    println!(
        "{behavior} for {} (git-koi chose {chosen}), {koi_body} body",
        development.observed_on
    );
    Ok(())
}
