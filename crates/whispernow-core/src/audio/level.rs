const NO_AUDIO_PEAK_THRESHOLD: f32 = 0.000_5;
const NO_AUDIO_RMS_THRESHOLD: f32 = 0.000_1;

/// Holds no audio samples, so it is safe to emit to diagnostics or a recording indicator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioLevelSummary {
    pub peak: f32,
    pub rms: f32,
    pub sample_count: u64,
}

impl AudioLevelSummary {
    /// Whether normalized audio with these levels holds more than flat device noise. No speech
    /// detector runs.
    #[must_use]
    pub fn has_microphone_audio(&self) -> bool {
        self.peak >= NO_AUDIO_PEAK_THRESHOLD || self.rms >= NO_AUDIO_RMS_THRESHOLD
    }

    /// The levels of this audio and `next` together.
    #[must_use]
    pub fn merge(self, next: Self) -> Self {
        let mut levels = AudioLevelAccumulator::default();
        levels.add(self);
        levels.add(next);
        levels.summary()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AudioLevelAccumulator {
    peak: f32,
    square_sum: f64,
    sample_count: u64,
}

impl AudioLevelAccumulator {
    pub fn observe(&mut self, samples: &[f32]) {
        for sample in samples.iter().copied() {
            self.peak = self.peak.max(sample.abs());
            self.square_sum += f64::from(sample) * f64::from(sample);
            self.sample_count = self.sample_count.saturating_add(1);
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "sample counts stay far below 2^52"
    )]
    fn add(&mut self, summary: AudioLevelSummary) {
        self.peak = self.peak.max(summary.peak);
        self.square_sum += f64::from(summary.rms).powi(2) * summary.sample_count as f64;
        self.sample_count = self.sample_count.saturating_add(summary.sample_count);
    }

    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "sample counts stay far below 2^52 and the RMS of samples in [-1, 1] fits f32"
    )]
    pub fn summary(&self) -> AudioLevelSummary {
        let rms = if self.sample_count == 0 {
            0.0
        } else {
            (self.square_sum / self.sample_count as f64).sqrt() as f32
        };
        AudioLevelSummary {
            peak: self.peak,
            rms,
            sample_count: self.sample_count,
        }
    }

    pub fn take_summary(&mut self) -> AudioLevelSummary {
        let result = self.summary();
        *self = Self::default();
        result
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn summary_reports_peak_rms_and_sample_count_then_resets() {
        let mut levels = AudioLevelAccumulator::default();
        levels.observe(&[0.0, 1.0, -1.0, 0.0]);
        let summary = levels.take_summary();
        assert_eq!(summary.peak, 1.0);
        assert!((summary.rms - (0.5_f32).sqrt()).abs() < 1.0e-6);
        assert_eq!(summary.sample_count, 4);
        assert_eq!(levels.summary(), AudioLevelSummary::default());
    }

    #[test]
    fn merged_summaries_match_the_summary_of_all_their_samples() {
        let summary = |samples: &[f32]| {
            let mut levels = AudioLevelAccumulator::default();
            levels.observe(samples);
            levels.summary()
        };
        let merged = summary(&[0.5, -0.25]).merge(summary(&[0.0, 0.0, 0.75]));
        let whole = summary(&[0.5, -0.25, 0.0, 0.0, 0.75]);
        assert_eq!(merged.peak, whole.peak);
        assert!((merged.rms - whole.rms).abs() < 1.0e-6);
        assert_eq!(merged.sample_count, whole.sample_count);
    }
}
