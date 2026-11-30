use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::{AppError, ErrorCategory, ModelId};

/// Never reused, so an entry's audio file name is unique.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct EntryId(pub i64);

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct UtcMillis(pub i64);

impl UtcMillis {
    #[must_use]
    pub fn now() -> Self {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(duration) => Self(i64::try_from(duration.as_millis()).unwrap_or(i64::MAX)),
            Err(error) => Self(-i64::try_from(error.duration().as_millis()).unwrap_or(i64::MAX)),
        }
    }

    #[must_use]
    pub const fn get(self) -> i64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub enum HistoryLimit {
    #[default]
    #[serde(rename = "20")]
    Last20,
    #[serde(rename = "100")]
    Last100,
    #[serde(rename = "1000")]
    Last1000,
    #[serde(rename = "unlimited")]
    Unlimited,
}

impl HistoryLimit {
    pub const ALL: [Self; 4] = [Self::Last20, Self::Last100, Self::Last1000, Self::Unlimited];

    #[must_use]
    pub const fn max_entries(self) -> Option<u32> {
        match self {
            Self::Last20 => Some(20),
            Self::Last100 => Some(100),
            Self::Last1000 => Some(1_000),
            Self::Unlimited => None,
        }
    }

    /// The smallest choice that keeps at least `entries`; `ALL` runs from smallest to largest.
    #[must_use]
    pub fn at_least(entries: u64) -> Self {
        Self::ALL
            .into_iter()
            .find(|limit| {
                limit
                    .max_entries()
                    .is_none_or(|kept| entries <= u64::from(kept))
            })
            .expect("Unlimited keeps every entry")
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Last20 => "Last 20",
            Self::Last100 => "Last 100",
            Self::Last1000 => "Last 1,000",
            Self::Unlimited => "Unlimited",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub enum HistoryRetention {
    #[default]
    #[serde(rename = "forever")]
    Forever,
    #[serde(rename = "7")]
    Days7,
    #[serde(rename = "14")]
    Days14,
    #[serde(rename = "30")]
    Days30,
    #[serde(rename = "90")]
    Days90,
}

impl HistoryRetention {
    pub const ALL: [Self; 5] = [
        Self::Days7,
        Self::Days14,
        Self::Days30,
        Self::Days90,
        Self::Forever,
    ];

    /// Entries older than this many days are deleted; `None` keeps them all.
    #[must_use]
    pub const fn days(self) -> Option<u64> {
        match self {
            Self::Forever => None,
            Self::Days7 => Some(7),
            Self::Days14 => Some(14),
            Self::Days30 => Some(30),
            Self::Days90 => Some(90),
        }
    }

    /// The shortest choice that keeps at least `days`, as [`HistoryLimit::at_least`] does for
    /// entries.
    #[must_use]
    pub fn at_least_days(days: u64) -> Self {
        Self::ALL
            .into_iter()
            .find(|retention| retention.days().is_none_or(|kept| days <= kept))
            .expect("Forever keeps every entry")
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Forever => "Forever",
            Self::Days7 => "7 days",
            Self::Days14 => "14 days",
            Self::Days30 => "30 days",
            Self::Days90 => "90 days",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryStatus {
    /// Transcribed and pasted.
    Ok,
    /// Not transcribed: recognition failed, or the app paused or closed first.
    Failed,
    Cancelled,
    /// Transcribed, but the text never reached the focused application.
    NotDelivered,
}

impl EntryStatus {
    pub const ALL: [Self; 4] = [Self::Ok, Self::Failed, Self::Cancelled, Self::NotDelivered];
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct HistoryEntry {
    pub id: EntryId,
    pub created_at: UtcMillis,
    pub duration_millis: Option<u64>,
    /// The recognized transcript; absent when recognition never produced one.
    pub raw_text: Option<String>,
    /// The text as pasted, after vocabulary replacements and AI cleanup, when it differs from
    /// the transcript.
    pub cleaned_text: Option<String>,
    pub status: EntryStatus,
    /// A plain-language explanation of a failure or an undelivered paste.
    pub error: Option<String>,
    pub audio_kept: bool,
}

impl HistoryEntry {
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        self.cleaned_text.as_deref().or(self.raw_text.as_deref())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewHistoryEntry {
    pub created_at: UtcMillis,
    pub duration_millis: u64,
    pub raw_text: Option<String>,
    pub cleaned_text: Option<String>,
    pub status: EntryStatus,
    pub error: Option<String>,
    pub asr_model_id: ModelId,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default)]
pub struct HistoryFilter {
    /// Keeps entries whose transcript or cleaned text contains this text, ignoring ASCII case.
    /// Blank text does not filter.
    pub query: String,
    /// A cancelled dictation is the user's choice, not a failure.
    pub failed_only: bool,
}

impl HistoryFilter {
    const MAX_QUERY_BYTES: usize = 256;

    #[must_use]
    pub fn search_text(&self) -> Option<&str> {
        let query = self.query.trim();
        (!query.is_empty()).then_some(query)
    }

    /// Whether the filter hides any entry.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.failed_only || self.search_text().is_some()
    }

    /// Refuses search text longer than 256 UTF-8 bytes.
    pub fn check_query_length(&self) -> Result<(), AppError> {
        if self.search_text().map_or(0, str::len) > Self::MAX_QUERY_BYTES {
            return Err(AppError::new(
                ErrorCategory::General,
                "text_too_large",
                "This search is too long. Shorten it and try again.",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct HistoryPageRequest {
    pub limit: u32,
    #[serde(default)]
    pub filter: HistoryFilter,
}

impl HistoryPageRequest {
    pub const DEFAULT_PAGE_SIZE: u32 = 30;

    #[must_use]
    pub fn first_page(filter: HistoryFilter) -> Self {
        Self {
            limit: Self::DEFAULT_PAGE_SIZE,
            filter,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct HistoryPage {
    pub entries: Vec<HistoryEntry>,
    pub has_more: bool,
}

#[cfg(test)]
mod tests {
    use super::{HistoryFilter, HistoryLimit};

    fn search(query: &str) -> HistoryFilter {
        HistoryFilter {
            query: query.to_owned(),
            failed_only: false,
        }
    }

    #[test]
    fn search_length_counts_the_utf8_bytes_of_the_trimmed_text() {
        // 85 three-byte characters fit in 256 bytes; 86 do not.
        assert!(search(&"字".repeat(85)).check_query_length().is_ok());
        let refused = search(&"字".repeat(86))
            .check_query_length()
            .expect_err("too long");
        assert_eq!(refused.code, "text_too_large");
        assert!(search(&" ".repeat(1_000)).check_query_length().is_ok());
        assert!(
            search(&format!("  {}  ", "a".repeat(256)))
                .check_query_length()
                .is_ok()
        );
    }

    #[test]
    fn only_search_text_or_the_failed_filter_makes_a_filter_active() {
        assert!(!HistoryFilter::default().is_active());
        assert!(!search("   ").is_active());
        assert!(search(" a ").is_active());
        assert!(
            HistoryFilter {
                failed_only: true,
                ..search("  ")
            }
            .is_active()
        );
    }

    #[test]
    fn history_limit_imports_to_the_smallest_choice_that_keeps_everything() {
        assert_eq!(HistoryLimit::at_least(1), HistoryLimit::Last20);
        assert_eq!(HistoryLimit::at_least(20), HistoryLimit::Last20);
        assert_eq!(HistoryLimit::at_least(21), HistoryLimit::Last100);
        assert_eq!(HistoryLimit::at_least(1_000), HistoryLimit::Last1000);
        assert_eq!(HistoryLimit::at_least(5_000), HistoryLimit::Unlimited);
        assert_eq!(HistoryLimit::at_least(u64::MAX), HistoryLimit::Unlimited);
        assert_eq!(
            serde_json::to_string(&HistoryLimit::Last100).expect("encode"),
            r#""100""#
        );
    }
}
