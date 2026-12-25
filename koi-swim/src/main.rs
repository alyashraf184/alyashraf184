//! Draws a pond of five koi for the profile README.
//!
//! The lead koi is the account's own git-koi koi (colors, size, markings from public
//! activity); four companions share its languages but get their own bodies, sizes,
//! and patterns. Every koi always swims: each follows its own closed path, and the
//! paths are searched so that no two koi ever come close, which also makes the GIF
//! loop seamlessly. The search starts from a fixed seed, so the dance stays the same.
//!
//! Usage: koi-swim LOGIN OUTPUT_DIR

use std::{borrow::Cow, collections::HashMap, env, error::Error, f64::consts::TAU, fs, path::PathBuf};

use git_koi::behavior::Behavior;
use git_koi::coat::KoiBody;
use git_koi::collect::{GhCli, collect_account_snapshot};
use git_koi::history::AccountSnapshot;
use git_koi::koi::{KoiDevelopment, derive_koi_development};
use git_koi::motion::{Course, FRAMES_PER_SECOND, calculate_swim_pose, frame_count};
use git_koi::render::{koi_spine_point_count, render_koi_on_trail};

/// Native pond size; shown at one GIF pixel per native pixel.
const POND_WIDTH: usize = 768;
const POND_HEIGHT: usize = 224;
/// Two cruise loops: 16 seconds.
const LOOP_FRAMES: u32 = 240;
/// Picks the dance: any other number gives the koi different paths.
const PATH_SEED: u64 = 1;

/// The companions: body, and their share of the lead koi's contributions.
const SCHOOL: [(KoiBody, f64); 5] = [
    (KoiBody::White, 1.0),
    (KoiBody::Gold, 0.7),
    (KoiBody::Asagi, 0.5),
    (KoiBody::Black, 0.35),
    (KoiBody::Tea, 0.25),
];

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [login, output_dir] = args.as_slice() else {
        return Err("usage: koi-swim LOGIN OUTPUT_DIR".into());
    };

    let today = chrono::Utc::now().date_naive();
    let snapshot = collect_account_snapshot(&GhCli, login, today).map_err(|e| e.to_string())?;
    let lead = derive_koi_development(&snapshot).map_err(|e| e.to_string())?;

    let fish: Vec<Fish> = SCHOOL
        .iter()
        .enumerate()
        .map(|(index, &(body, share))| Fish::new(&snapshot, &lead, index, body, share))
        .collect::<Result<_, _>>()?;
    for f in &fish {
        println!(
            "{:?} koi: {} contributions, body {} px",
            f.body, f.development.total_contributions, f.spine_points
        );
    }

    let cruise = CruiseProgress::new();
    let paths = plan_paths(&fish, &cruise, PATH_SEED)?;

    let mut frames = Vec::with_capacity(LOOP_FRAMES as usize);
    for t in 0..LOOP_FRAMES {
        let mut pond = vec![[0u8; 4]; POND_WIDTH * POND_HEIGHT];
        for (f, path) in fish.iter().zip(&paths) {
            let centers = path.spine(&cruise, t, f.spine_points, 1.0);
            let pose = calculate_swim_pose(Behavior::Cruise, t + path.stroke_offset);
            let tile = render_koi_on_trail(&f.development, f.body, &pose, &centers);
            blit(&mut pond, &tile.rgba_pixels, tile.left, tile.top);
        }
        frames.push(pond);
    }

    let gif = encode_gif(&frames)?;
    let dir = PathBuf::from(output_dir);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("pond.gif"), &gif)?;
    println!(
        "5 koi swimming: {} frames, {} KB",
        frames.len(),
        gif.len() / 1024
    );
    Ok(())
}

struct Fish {
    body: KoiBody,
    development: KoiDevelopment,
    spine_points: usize,
    /// Clearance kept around the spine for the body and fins.
    reach: f64,
}

impl Fish {
    fn new(
        snapshot: &AccountSnapshot,
        lead: &KoiDevelopment,
        index: usize,
        body: KoiBody,
        share: f64,
    ) -> Result<Self, Box<dyn Error>> {
        let mut development = derive_koi_development(snapshot).map_err(|e| e.to_string())?;
        if index > 0 {
            development.total_contributions =
                ((lead.total_contributions as f64 * share) as u64).max(40);
            development.identity_seed = splitmix(lead.identity_seed ^ (index as u64 * 0x9E37));
        }
        let spine_points = koi_spine_point_count(development.total_contributions);
        Ok(Self {
            body,
            development,
            spine_points,
            reach: 0.2 * spine_points as f64 + 3.0,
        })
    }
}

/// How far along a cruise lap the git-koi stroke rhythm has carried the koi, in laps,
/// for any frame; it speeds up after each stroke and coasts through the glide.
struct CruiseProgress {
    laps_at_frame: Vec<f64>,
}

impl CruiseProgress {
    fn new() -> Self {
        let n = frame_count(Behavior::Cruise);
        let angle = |f: u32| match calculate_swim_pose(Behavior::Cruise, f).course {
            Course::Lap { angle_radians } => angle_radians,
            Course::Hover { .. } => 0.0,
        };
        // Unwrap the lap angle in whichever direction it turns, then scale so one
        // cruise loop is exactly one lap.
        let mut travelled = vec![0.0];
        for f in 1..=n {
            let turn = (angle(f) - angle(f - 1) + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
            travelled.push(travelled[f as usize - 1] + turn.abs());
        }
        let total = travelled[n as usize];
        let laps_at_frame = travelled[..n as usize].iter().map(|a| a / total).collect();
        Self { laps_at_frame }
    }

    fn laps(&self, frame: u32) -> f64 {
        let n = self.laps_at_frame.len() as u32;
        f64::from(frame / n) + self.laps_at_frame[(frame % n) as usize]
    }
}

/// A closed Lissajous path, swum at constant speed apart from the stroke surges.
struct SwimPath {
    /// Points along the path, equally spaced in the curve parameter.
    points: Vec<[f64; 2]>,
    /// Arc length at each point; the last entry is the full length.
    arc: Vec<f64>,
    start_fraction: f64,
    stroke_offset: u32,
}

const PATH_SAMPLES: usize = 4096;

impl SwimPath {
    fn new(params: &PathParams) -> Self {
        let mut points = Vec::with_capacity(PATH_SAMPLES + 1);
        for i in 0..=PATH_SAMPLES {
            let mut u = i as f64 / PATH_SAMPLES as f64;
            if params.reverse {
                u = 1.0 - u;
            }
            points.push([
                params.center[0] + params.amplitude[0] * (TAU * params.freq[0] * u + params.phase[0]).sin(),
                params.center[1] + params.amplitude[1] * (TAU * params.freq[1] * u + params.phase[1]).sin(),
            ]);
        }
        let mut arc = vec![0.0];
        for i in 1..points.len() {
            let d = distance(points[i], points[i - 1]);
            arc.push(arc[i - 1] + d);
        }
        Self {
            points,
            arc,
            start_fraction: params.start_fraction,
            stroke_offset: params.stroke_offset,
        }
    }

    fn length(&self) -> f64 {
        *self.arc.last().unwrap()
    }

    fn at_arc(&self, s: f64) -> [f64; 2] {
        let s = s.rem_euclid(self.length());
        let i = self.arc.partition_point(|&a| a <= s).clamp(1, self.arc.len() - 1);
        let (a0, a1) = (self.arc[i - 1], self.arc[i]);
        let k = if a1 > a0 { (s - a0) / (a1 - a0) } else { 0.0 };
        let (p, q) = (self.points[i - 1], self.points[i]);
        [p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]
    }

    /// Spine center points, head first, `step` pixels apart, at frame `t`.
    fn spine(&self, cruise: &CruiseProgress, t: u32, count: usize, step: f64) -> Vec<[f64; 2]> {
        let laps_per_loop = cruise.laps(LOOP_FRAMES);
        let progress = (cruise.laps(t + self.stroke_offset) - cruise.laps(self.stroke_offset))
            / laps_per_loop;
        let head = (self.start_fraction + progress) * self.length();
        (0..count).map(|k| self.at_arc(head - k as f64 * step)).collect()
    }

    /// The tightest turn on the path, as a radius in pixels.
    fn min_turn_radius(&self) -> f64 {
        let step = 4.0;
        let n = (self.length() / step) as usize;
        let mut min_radius = f64::INFINITY;
        for i in 0..n {
            let s = i as f64 * step;
            let (a, b, c) = (self.at_arc(s - step), self.at_arc(s), self.at_arc(s + step));
            let turn = (angle_of(b, c) - angle_of(a, b) + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
            if turn.abs() > 1e-9 {
                min_radius = min_radius.min(step / turn.abs());
            }
        }
        min_radius
    }
}

struct PathParams {
    center: [f64; 2],
    amplitude: [f64; 2],
    freq: [f64; 2],
    phase: [f64; 2],
    reverse: bool,
    start_fraction: f64,
    stroke_offset: u32,
}

/// One route a koi could swim, with where its spine is through the loop.
struct Candidate {
    params: PathParams,
    /// Spine points, head first, for every checked frame.
    spines: Vec<Vec<[f64; 2]>>,
}

const CHECK_EVERY_FRAMES: usize = 2;
const CHECK_STEP_PIXELS: f64 = 6.0;

/// Find one path per koi so that all stay in the pond, turn gently, swim near the
/// cruise pace, and keep clear of each other in every frame. Each koi first gets a pool
/// of paths that are fine on their own; then a set that fits together is picked.
fn plan_paths(fish: &[Fish], cruise: &CruiseProgress, seed: u64) -> Result<Vec<SwimPath>, Box<dyn Error>> {
    const ROUNDS: usize = 40;
    const POOL_SIZE: usize = 400;
    let mut rng = seed;
    for _round in 0..ROUNDS {
        let pools: Vec<Vec<Candidate>> = fish
            .iter()
            .map(|f| (0..POOL_SIZE).map(|_| draw_candidate(f, cruise, &mut rng)).collect::<Result<_, _>>())
            .collect::<Result<_, _>>()?;
        let open = pools.iter().map(|pool| (0..pool.len()).collect()).collect();
        let mut chosen = Vec::new();
        if choose_clear_set(fish, &pools, open, &mut chosen) {
            return Ok(chosen
                .iter()
                .zip(&pools)
                .map(|(&i, pool)| SwimPath::new(&pool[i].params))
                .collect());
        }
    }
    Err("found no set of paths that keeps the koi apart".into())
}

/// Draw random paths until one suits this koi swimming alone.
fn draw_candidate(f: &Fish, cruise: &CruiseProgress, rng: &mut u64) -> Result<Candidate, Box<dyn Error>> {
    // Lap speed in git-koi's cruise: about 4.6 px a frame for a full-size lap.
    let target_length = 4.6 * f64::from(LOOP_FRAMES);
    let frequencies: [[f64; 2]; 4] = [[1.0, 1.0], [1.0, 2.0], [2.0, 1.0], [2.0, 2.0]];
    let pond = [POND_WIDTH as f64, POND_HEIGHT as f64];
    let samples = (f.spine_points as f64 / CHECK_STEP_PIXELS).ceil() as usize + 1;
    for _try in 0..100_000 {
        let freq = frequencies[(next(rng) * frequencies.len() as f64) as usize];
        let params = PathParams {
            center: [pond[0] * (0.3 + 0.4 * next(rng)), pond[1] * (0.4 + 0.2 * next(rng))],
            amplitude: [pond[0] * (0.12 + 0.3 * next(rng)), pond[1] * (0.12 + 0.3 * next(rng))],
            freq,
            phase: [TAU * next(rng), TAU * next(rng)],
            reverse: next(rng) < 0.5,
            start_fraction: next(rng),
            stroke_offset: (next(rng) * f64::from(frame_count(Behavior::Cruise))) as u32,
        };
        // The path reaches center ± amplitude, so this keeps the whole koi in the pond.
        if (0..2).any(|axis| {
            params.center[axis] - params.amplitude[axis] < f.reach
                || params.center[axis] + params.amplitude[axis] > pond[axis] - f.reach
        }) {
            continue;
        }
        let path = SwimPath::new(&params);
        let ratio = path.length() / target_length;
        if !(0.75..=1.3).contains(&ratio) || path.min_turn_radius() < 0.4 * f.spine_points as f64 {
            continue;
        }
        let spines = (0..LOOP_FRAMES)
            .step_by(CHECK_EVERY_FRAMES)
            .map(|t| path.spine(cruise, t, samples, CHECK_STEP_PIXELS))
            .collect();
        return Ok(Candidate { params, spines });
    }
    Err("found no path that fits a koi in the pond".into())
}

/// Pick one candidate per koi, all clear of each other. `open` lists, for each koi, the
/// candidates still clear of every koi chosen so far; a choice that leaves some later
/// koi with none is undone at once.
fn choose_clear_set(
    fish: &[Fish],
    pools: &[Vec<Candidate>],
    open: Vec<Vec<usize>>,
    chosen: &mut Vec<usize>,
) -> bool {
    let koi = chosen.len();
    if koi == fish.len() {
        return true;
    }
    for &i in &open[koi] {
        let mut still_open = vec![Vec::new(); fish.len()];
        let fits = (koi + 1..fish.len()).all(|other| {
            still_open[other] = open[other]
                .iter()
                .copied()
                .filter(|&j| stay_clear(&fish[koi], &pools[koi][i], &fish[other], &pools[other][j]))
                .collect();
            !still_open[other].is_empty()
        });
        if fits {
            chosen.push(i);
            if choose_clear_set(fish, pools, still_open, chosen) {
                return true;
            }
            chosen.pop();
        }
    }
    false
}

/// Whether two koi on these paths keep their distance in every checked frame.
fn stay_clear(a: &Fish, a_path: &Candidate, b: &Fish, b_path: &Candidate) -> bool {
    const GAP_PIXELS: f64 = 4.0;
    let clearance = a.reach + b.reach + GAP_PIXELS;
    a_path.spines.iter().zip(&b_path.spines).all(|(a_spine, b_spine)| {
        // Heads this far apart cannot have touching bodies; skip the full check.
        let bodies = CHECK_STEP_PIXELS * (a_spine.len() + b_spine.len()) as f64;
        distance(a_spine[0], b_spine[0]) > clearance + bodies
            || a_spine
                .iter()
                .all(|&p| b_spine.iter().all(|&q| distance(p, q) >= clearance))
    })
}

fn blit(pond: &mut [[u8; 4]], tile: &[[u8; 4]], left: i32, top: i32) {
    let tile_side = (tile.len() as f64).sqrt() as i32;
    for y in 0..tile_side {
        let py = top + y;
        if !(0..POND_HEIGHT as i32).contains(&py) {
            continue;
        }
        for x in 0..tile_side {
            let px = left + x;
            if !(0..POND_WIDTH as i32).contains(&px) {
                continue;
            }
            let pixel = tile[(y * tile_side + x) as usize];
            if pixel[3] != 0 {
                pond[py as usize * POND_WIDTH + px as usize] = pixel;
            }
        }
    }
}

/// Encode the loop as git-koi does: forever, at FRAMES_PER_SECOND, each frame cropped
/// to its drawn box with an exact palette, cleared before the next. Frames with more
/// than 255 colors fall back to a quantized palette.
fn encode_gif(frames: &[Vec<[u8; 4]>]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut encoder = gif::Encoder::new(Vec::new(), POND_WIDTH as u16, POND_HEIGHT as u16, &[])?;
    encoder.set_repeat(gif::Repeat::Infinite)?;
    let elapsed = |i: usize| {
        let fps = FRAMES_PER_SECOND as usize;
        ((i * 200 + fps) / (2 * fps)) as u16
    };
    for (i, pixels) in frames.iter().enumerate() {
        let (mut l, mut t, mut r, mut b) = (POND_WIDTH, POND_HEIGHT, 0, 0);
        for (k, p) in pixels.iter().enumerate() {
            if p[3] != 0 {
                let (x, y) = (k % POND_WIDTH, k / POND_WIDTH);
                l = l.min(x);
                t = t.min(y);
                r = r.max(x);
                b = b.max(y);
            }
        }
        if l > r {
            (l, t, r, b) = (0, 0, 0, 0);
        }
        let (w, h) = (r + 1 - l, b + 1 - t);
        let mut palette: HashMap<[u8; 3], u8> = HashMap::new();
        let mut palette_bytes = vec![0u8; 3];
        let mut indices = Vec::with_capacity(w * h);
        let mut exact = true;
        'rows: for y in t..=b {
            for x in l..=r {
                let [red, green, blue, alpha] = pixels[y * POND_WIDTH + x];
                if alpha == 0 {
                    indices.push(0);
                    continue;
                }
                let index = match palette.get(&[red, green, blue]) {
                    Some(&index) => index,
                    None if palette.len() == 255 => {
                        exact = false;
                        break 'rows;
                    }
                    None => {
                        let index = palette.len() as u8 + 1;
                        palette.insert([red, green, blue], index);
                        palette_bytes.extend([red, green, blue]);
                        index
                    }
                };
                indices.push(index);
            }
        }
        let mut frame = if exact {
            gif::Frame {
                transparent: Some(0),
                palette: Some(palette_bytes),
                buffer: Cow::Owned(indices),
                ..gif::Frame::default()
            }
        } else {
            let mut cropped = Vec::with_capacity(w * h * 4);
            for y in t..=b {
                for x in l..=r {
                    cropped.extend(pixels[y * POND_WIDTH + x]);
                }
            }
            gif::Frame::from_rgba_speed(w as u16, h as u16, &mut cropped, 10)
        };
        frame.left = l as u16;
        frame.top = t as u16;
        frame.width = w as u16;
        frame.height = h as u16;
        frame.delay = elapsed(i + 1) - elapsed(i);
        frame.dispose = gif::DisposalMethod::Background;
        encoder.write_frame(&frame)?;
    }
    Ok(encoder.into_inner()?)
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn angle_of(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[1] - a[1]).atan2(b[0] - a[0])
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// A uniform number in [0, 1).
fn next(state: &mut u64) -> f64 {
    *state = splitmix(*state);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}
