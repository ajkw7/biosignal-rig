//! rig-cli: run the biosig-core pipelines over a CSV log and print JSON lines.
//!
//!   rig-cli ecg --fs 360 [--mains 50] [--flat-pp 0.05] [--rail-lo -5 --rail-hi 5]
//!               [--hf-max 0.35] [--mains-max 0.25] [--lf-cut 0.8 --lf-max 0.85]
//!               [--excursion-k 2.5] [--delay-comp 0.0056] [--col 0] [--dump-filtered out.csv] FILE.csv
//!   rig-cli emg --fs 1000 [--mains 50] [--rest 2 --k 5] [--flat-pp 0.002]
//!               [--rail-lo -1e30 --rail-hi 1e30] [--onsets raw|checked|confirmed]
//!               [--col 0] [--env-out env.csv] FILE.csv
//!   rig-cli ppg --fs 100 [--finger-min 20000] [--cal-a 110 --cal-b 25]
//!               [--sat-level 262141] [--red-col 0 --ir-col 1] FILE.csv
//!
//! Lines whose chosen column(s) do not parse as numbers (headers, comments) are skipped.

use biosig_core::{EcgFilter, EmgProcessor, OnsetEvent, PulseOx, QrsDetector, QualityConfig, QualityMonitor, WindowReport};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

const USAGE: &str = "\
usage:
  rig-cli ecg [options] FILE.csv
  rig-cli emg [options] FILE.csv
  rig-cli ppg [options] FILE.csv

common options:
  --fs <hz>             sample rate (>= 1.0)
  --mains <hz>          mains frequency (default 50)
  --flat-pp <val>       flat-line peak-to-peak threshold
  --rail-lo <val>       ADC low rail
  --rail-hi <val>       ADC high rail

ecg options:
  --col <idx>           0-based CSV column (default 0)
  --hf-max <val>        max HF/total RMS ratio
  --mains-max <val>     max mains power fraction
  --lf-cut <hz>         LF motion cutoff
  --lf-max <val>        max LF/total RMS ratio
  --excursion-k <val>   excursion multiplier
  --delay-comp <s>      filter delay compensation in seconds
  --dump-filtered PATH  write filtered samples to PATH

emg options:
  --col <idx>           0-based CSV column (default 0)
  --rest <s>            initial rest duration in seconds (default 2)
  --k <val>             onset threshold multiplier (default 5)
  --onsets raw          every threshold crossing, whatever the signal quality (default)
  --onsets checked      as the firmware does: onsets at once, then a verdict event for each
  --onsets confirmed    only onsets that passed the check
  --env-out PATH        write envelope,active CSV to PATH

ppg options:
  --red-col <idx>       0-based red column (default 0)
  --ir-col <idx>        0-based IR column (default 1)
  --finger-min <val>    minimum IR DC count (default 20000)
  --cal-a <val>         SpO2 intercept (default 110)
  --cal-b <val>         SpO2 slope (default 25)
  --sat-level <val>     ADC saturation threshold (default 262141)";

struct Args {
    mode: String,
    opts: HashMap<String, String>,
    file: String,
}

fn allowed_opts(mode: &str) -> &'static [&'static str] {
    match mode {
        "ecg" => &[
            "fs", "mains", "flat-pp", "rail-lo", "rail-hi", "hf-max", "mains-max",
            "lf-cut", "lf-max", "excursion-k", "delay-comp", "col", "dump-filtered",
        ],
        "emg" => &["fs", "mains", "flat-pp", "rail-lo", "rail-hi", "rest", "k", "onsets", "col", "env-out"],
        "ppg" => &["fs", "finger-min", "cal-a", "cal-b", "sat-level", "red-col", "ir-col"],
        _ => &[],
    }
}

enum ParseOutcome {
    Help,
    Parsed(Args),
}

fn parse_args() -> Result<ParseOutcome, String> {
    let mut it = std::env::args().skip(1);
    let first = match it.next() {
        Some(a) if a == "-h" || a == "--help" => return Ok(ParseOutcome::Help),
        Some(a) => a,
        None => return Err("usage: rig-cli <ecg|emg|ppg> [options] FILE".into()),
    };
    if !matches!(first.as_str(), "ecg" | "emg" | "ppg") {
        return Err(format!("unknown mode {first}"));
    }
    let allowed = allowed_opts(&first);
    let mut opts = HashMap::new();
    let mut file = None;
    while let Some(a) = it.next() {
        if a == "-h" || a == "--help" {
            return Ok(ParseOutcome::Help);
        }
        if let Some(k) = a.strip_prefix("--") {
            if !allowed.contains(&k) {
                return Err(format!("unknown option --{k} for mode {first}"));
            }
            let v = it.next().ok_or_else(|| format!("--{k} needs a value"))?;
            opts.insert(k.to_string(), v);
        } else if file.is_none() {
            file = Some(a);
        } else {
            return Err(format!("unexpected positional argument: {a}"));
        }
    }
    Ok(ParseOutcome::Parsed(Args {
        mode: first,
        opts,
        file: file.ok_or("missing input FILE")?,
    }))
}

impl Args {
    fn f(&self, k: &str, d: f32) -> Result<f32, String> {
        match self.opts.get(k) {
            Some(v) => v.parse::<f32>().map_err(|_| format!("invalid float for --{k}: {v}")),
            None => Ok(d),
        }
    }
    fn u(&self, k: &str, d: usize) -> Result<usize, String> {
        match self.opts.get(k) {
            Some(v) => v.parse::<usize>().map_err(|_| format!("invalid integer for --{k}: {v}")),
            None => Ok(d),
        }
    }
}

fn parse_line_col1(line: &str, col: usize) -> Option<f32> {
    line.split(',').nth(col)?.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_line_col2(line: &str, c0: usize, c1: usize) -> Option<(f32, f32)> {
    let mut v0 = None;
    let mut v1 = None;
    let max_c = c0.max(c1);
    for (idx, field) in line.split(',').enumerate() {
        if idx == c0 {
            v0 = field.trim().parse::<f32>().ok().filter(|v| v.is_finite());
        }
        if idx == c1 {
            v1 = field.trim().parse::<f32>().ok().filter(|v| v.is_finite());
        }
        if idx >= max_c {
            break;
        }
    }
    Some((v0?, v1?))
}

fn q_json(w: &WindowReport) -> String {
    format!(
        "{{\"type\":\"quality\",\"start\":{},\"flags\":{},\"pp\":{:.6},\"rms\":{:.6},\"sat_frac\":{:.4},\"hf_ratio\":{:.4},\"lf_ratio\":{:.4},\"mains_frac\":{:.4}}}",
        w.start, w.flags, w.pp, w.rms, w.sat_frac, w.hf_ratio, w.lf_ratio, w.mains_frac
    )
}

fn run() -> Result<(), String> {
    let a = match parse_args()? {
        ParseOutcome::Help => {
            println!("{USAGE}");
            return Ok(());
        }
        ParseOutcome::Parsed(args) => args,
    };
    let fs = a.f("fs", 250.0)?;
    if !fs.is_finite() || fs < 1.0 {
        return Err(format!("--fs must be >= 1.0 (got {fs})"));
    }
    let rdr = BufReader::new(File::open(&a.file).map_err(|e| format!("{}: {e}", a.file))?);
    let out = std::io::stdout();
    let mut out = BufWriter::new(out.lock());
    match a.mode.as_str() {
        "ecg" => {
            let col = a.u("col", 0)?;
            let mains = a.f("mains", 50.0)?;
            let mut qcfg = QualityConfig::ecg(
                fs,
                a.f("rail-lo", -1e30)?,
                a.f("rail-hi", 1e30)?,
                a.f("flat-pp", 0.02)?,
                mains,
            );
            qcfg.hf_max = a.f("hf-max", qcfg.hf_max)?;
            qcfg.mains_max = a.f("mains-max", qcfg.mains_max)?;
            qcfg.lf_cut = a.f("lf-cut", qcfg.lf_cut)?;
            qcfg.lf_max = a.f("lf-max", qcfg.lf_max)?;
            qcfg.excursion_k = a.f("excursion-k", qcfg.excursion_k)?;
            let mut q = QualityMonitor::new(qcfg);
            let mut filt = EcgFilter::new(fs, mains);
            let mut det = QrsDetector::new(fs);
            if a.opts.contains_key("delay-comp") {
                det = det.with_delay_comp(a.f("delay-comp", biosig_core::ecg::ECG_FILTER_DELAY_S)?);
            }
            let mut dump = match a.opts.get("dump-filtered") {
                Some(p) => Some(BufWriter::new(File::create(p).map_err(|e| e.to_string())?)),
                None => None,
            };
            let mut n_samples: u64 = 0;
            for line in rdr.lines() {
                let line = line.map_err(|e| e.to_string())?;
                let Some(v) = parse_line_col1(&line, col) else { continue };
                n_samples += 1;
                if let Some(w) = q.push(v) {
                    writeln!(out, "{}", q_json(&w)).map_err(|e| e.to_string())?;
                }
                let y = filt.process(v);
                if let Some(d) = dump.as_mut() {
                    writeln!(d, "{y:.6}").map_err(|e| e.to_string())?;
                }
                if let Some(b) = det.push(y) {
                    writeln!(
                        out,
                        "{{\"type\":\"beat\",\"index\":{},\"emitted_at\":{},\"rr_s\":{:.4},\"searchback\":{},\"corr\":{:.4}}}",
                        b.index, b.emitted_at, b.rr_s, b.searchback, b.corr
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            writeln!(
                out,
                "{{\"type\":\"summary\",\"samples\":{},\"hr_bpm\":{}}}",
                n_samples,
                det.heart_rate_bpm().map_or("null".into(), |h| format!("{h:.2}"))
            )
            .map_err(|e| e.to_string())?;
        }
        "emg" => {
            let col = a.u("col", 0)?;
            let mains = a.f("mains", 50.0)?;
            let qcfg = QualityConfig::emg(
                fs,
                a.f("rail-lo", -1e30)?,
                a.f("rail-hi", 1e30)?,
                a.f("flat-pp", 0.002)?,
                mains,
            );
            let mut q = QualityMonitor::new(qcfg);
            let mut p = EmgProcessor::new(fs, mains, a.f("rest", 2.0)?, a.f("k", 5.0)?);
            let raw = match a.opts.get("onsets").map_or("raw", |s| s) {
                "raw" => true,
                s @ ("checked" | "confirmed") => {
                    p.check_onsets(&qcfg, 0.0, s == "confirmed");
                    false
                }
                s => return Err(format!("--onsets must be raw, checked or confirmed (got {s})")),
            };
            let mut q_flags = 0;
            let mut env = match a.opts.get("env-out") {
                Some(p) => Some(BufWriter::new(File::create(p).map_err(|e| e.to_string())?)),
                None => None,
            };
            let mut i: u64 = 0;
            for line in rdr.lines() {
                let line = line.map_err(|e| e.to_string())?;
                let Some(v) = parse_line_col1(&line, col) else { continue };
                let w = q.push(v);
                if let Some(w) = &w {
                    writeln!(out, "{}", q_json(w)).map_err(|e| e.to_string())?;
                    q_flags = w.flags;
                }
                let o = if raw { p.push(v) } else { p.push_flagged(v, q_flags) };
                if let Some(d) = env.as_mut() {
                    writeln!(d, "{:.6},{}", o.envelope, o.active as u8).map_err(|e| e.to_string())?;
                }
                if raw && o.onset {
                    writeln!(out, "{{\"type\":\"onset\",\"index\":{i}}}").map_err(|e| e.to_string())?;
                }
                if !raw && w.is_some() {
                    p.end_window(q_flags);
                }
                while let Some(e) = p.next_event() {
                    match e {
                        OnsetEvent::Onset(at) => writeln!(out, "{{\"type\":\"onset\",\"index\":{at},\"emitted_at\":{i}}}"),
                        OnsetEvent::Confirmed(at) | OnsetEvent::Retracted(at) => {
                            let ok = e == OnsetEvent::Confirmed(at);
                            writeln!(out, "{{\"type\":\"verdict\",\"index\":{at},\"emitted_at\":{i},\"ok\":{ok}}}")
                        }
                    }
                    .map_err(|e| e.to_string())?;
                }
                i += 1;
            }
            writeln!(out, "{{\"type\":\"summary\",\"samples\":{},\"threshold\":{:.6}}}", i, p.threshold())
                .map_err(|e| e.to_string())?;
        }
        "ppg" => {
            let rcol = a.u("red-col", 0)?;
            let icol = a.u("ir-col", 1)?;
            let mut p = PulseOx::new(fs, a.f("finger-min", 20000.0)?);
            p.set_calibration(a.f("cal-a", 110.0)?, a.f("cal-b", 25.0)?);
            if a.opts.contains_key("sat-level") {
                p.set_sat_level(a.f("sat-level", 262_141.0)?);
            }
            let step = (fs as usize).max(1);
            let mut i: usize = 0;
            for line in rdr.lines() {
                let line = line.map_err(|e| e.to_string())?;
                let Some((r, ir)) = parse_line_col2(&line, rcol, icol) else { continue };
                p.push(r, ir);
                i += 1;
                if i % step == 0 {
                    let e = p.estimate();
                    let o = |v: Option<f32>| v.map_or("null".to_string(), |x| format!("{x:.2}"));
                    writeln!(
                        out,
                        "{{\"type\":\"estimate\",\"t_s\":{},\"hr_bpm\":{},\"spo2\":{},\"ratio_r\":{},\"pi_pct\":{:.3},\"flags\":{}}}",
                        i / step,
                        o(e.hr_bpm),
                        o(e.spo2),
                        o(e.ratio_r),
                        e.pi_pct,
                        e.flags
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
        }
        m => return Err(format!("unknown mode {m}")),
    }
    out.flush().map_err(|e| e.to_string())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_parsers_reject_non_finite_values() {
        assert_eq!(parse_line_col1("1.5,NaN", 0), Some(1.5));
        assert_eq!(parse_line_col1("NaN", 0), None);
        assert_eq!(parse_line_col1("inf", 0), None);
        assert_eq!(parse_line_col1("-inf", 0), None);
        assert_eq!(parse_line_col2("1.0,2.0", 0, 1), Some((1.0, 2.0)));
        assert_eq!(parse_line_col2("1.0,NaN", 0, 1), None);
        assert_eq!(parse_line_col2("inf,2.0", 0, 1), None);
    }
}
