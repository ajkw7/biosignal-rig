//! biosig-core: allocation-free DSP for cheap DIY biosignal rigs.
//!
//! * `biquad`  – RBJ biquad filters (HP / LP / notch / band-pass) and cascades
//! * `quality` – windowed artefact detector (flat-line, rail saturation, HF noise,
//!               mains pickup, low-frequency motion, amplitude excursion)
//! * `ecg`     – ECG conditioning chain + streaming Pan-Tompkins-style QRS detector
//! * `emg`     – EMG band-pass, notch, RMS envelope and onset detector
//! * `ppg`     – MAX30102-style red/IR processing: HR, perfusion index, SpO2 (uncalibrated)
//!
//! Everything is `no_std`, uses `f32`, and has fixed-size state, so the same code
//! runs on an ESP32 and on a laptop. Not a medical device.
#![cfg_attr(not(feature = "std"), no_std)]

pub mod biquad;
pub mod ecg;
pub mod emg;
pub mod ppg;
pub mod quality;

pub use biquad::{Biquad, Cascade};
pub use ecg::{Beat, EcgFilter, QrsDetector};
pub use emg::{EmgOut, EmgProcessor};
pub use ppg::{PulseOx, PulseOxOut};
pub use quality::{flags, QualityConfig, QualityMonitor, WindowReport};
