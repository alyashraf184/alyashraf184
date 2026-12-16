//! Draws the profile koi with git-koi, but never lets it rest or hover:
//! quiet days and surface feeding become an everyday cruise. Darting stays.
//!
//! Usage: koi-swim LOGIN OUTPUT_DIR

use std::{env, error::Error, fs, path::PathBuf};

use git_koi::behavior::{Behavior, select_behavior};
use git_koi::coat::KoiBody;
use git_koi::collect::{GhCli, collect_account_snapshot};
use git_koi::koi::derive_koi_development;
use git_koi::motion::frame_count;
use git_koi::output::{encode_gif, encode_png};
use git_koi::render::{render_koi, render_swim_frame};

const KOI_BODY: KoiBody = KoiBody::White;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [login, output_dir] = args.as_slice() else {
        return Err("usage: koi-swim LOGIN OUTPUT_DIR".into());
    };

    let today = chrono::Utc::now().date_naive();
    let snapshot = collect_account_snapshot(&GhCli, login, today).map_err(|e| e.to_string())?;
    let development = derive_koi_development(&snapshot).map_err(|e| e.to_string())?;

    let chosen = select_behavior(&development);
    let behavior = match chosen {
        Behavior::Dart => Behavior::Dart,
        _ => Behavior::Cruise,
    };

    let frames: Vec<_> = (0..frame_count(behavior))
        .map(|i| render_swim_frame(&development, KOI_BODY, behavior, i))
        .collect();
    let gif = encode_gif(&frames).map_err(|e| e.to_string())?;
    let png = encode_png(&render_koi(&development, KOI_BODY))?;

    let dir = PathBuf::from(output_dir);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("koi.gif"), gif)?;
    fs::write(dir.join("koi.png"), png)?;
    println!(
        "{behavior:?} for {} (git-koi chose {chosen:?})",
        development.observed_on
    );
    Ok(())
}
