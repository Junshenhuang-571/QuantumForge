//! Reproducibility metadata for QML experiments.
//!
//! Every quantum-ML result depends on a seed, a shot budget and a simulator
//! configuration. [`ExperimentReport`] carries those facts next to the result
//! so a JSON artifact can be reproduced instead of merely described.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

/// Metadata for one reproducible experiment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExperimentReport {
    /// Short experiment name.
    pub experiment: String,
    /// Crate version that produced the result.
    pub crate_version: String,
    /// Git commit that produced the result, when supplied by the caller.
    pub git_sha: String,
    /// Seed used by the experiment, if applicable.
    pub seed: Option<u64>,
    /// Shots per estimate, if applicable.
    pub shots: Option<usize>,
    /// Configuration entries such as `feature_map` or `quadratic_features`.
    pub config: BTreeMap<String, String>,
    /// Ridge or QNG regularization, if applicable.
    pub alpha: Option<f64>,
    /// Number of dataset rows or observations.
    pub records: usize,
    /// Wall-clock microseconds measured inside the experiment.
    pub elapsed_micros: u128,
    #[serde(skip)]
    start: Option<Instant>,
}

impl ExperimentReport {
    /// Starts a report. Pass the commit from `git rev-parse HEAD` in tooling.
    pub fn new(experiment: &str, git_sha: &str) -> Self {
        Self {
            experiment: experiment.to_owned(),
            crate_version: env!("CARGO_PKG_VERSION").to_owned(),
            git_sha: git_sha.to_owned(),
            seed: None,
            shots: None,
            config: BTreeMap::new(),
            alpha: None,
            records: 0,
            elapsed_micros: 0,
            start: Some(Instant::now()),
        }
    }

    /// Adds or replaces a configuration entry.
    pub fn with_config(mut self, key: &str, value: &str) -> Self {
        self.config.insert(key.to_owned(), value.to_owned());
        self
    }

    /// Sets the seed and shot budget.
    pub fn with_sampling(mut self, seed: u64, shots: usize) -> Self {
        self.seed = Some(seed);
        self.shots = Some(shots);
        self
    }

    /// Sets the regularization strength.
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = Some(alpha);
        self
    }

    /// Sets the number of observations.
    pub fn with_records(mut self, records: usize) -> Self {
        self.records = records;
        self
    }

    /// Stops the timer and returns the completed report.
    pub fn finish(mut self) -> Self {
        if let Some(start) = self.start {
            self.elapsed_micros = start.elapsed().as_micros();
        }
        self
    }

    /// Serializes the report to compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}
