use std::{
    collections::HashMap,
    sync::Mutex,
    time::{Duration, Instant},
};

use super::Gateway;
use crate::SETTINGS_WINDOW;

/// A page that crashes while it loads would otherwise reload forever.
const MIN_RELOAD_INTERVAL: Duration = Duration::from_secs(30);

/// When each window's page was last reloaded after a crash.
#[derive(Default)]
pub(super) struct PageReloads(Mutex<HashMap<String, Instant>>);

impl PageReloads {
    /// Returns false when the last reload was too recent to try another.
    fn begin(&self, window: &str, now: Instant) -> bool {
        let mut reloads = self.0.lock().expect("page reloads lock poisoned");
        let too_soon = reloads
            .get(window)
            .is_some_and(|last| now.duration_since(*last) < MIN_RELOAD_INTERVAL);
        if !too_soon {
            reloads.insert(window.to_owned(), now);
        }
        !too_soon
    }
}

impl Gateway {
    /// Logs the panic and returns whether the page should reload, the only way its controls come
    /// back. The page does it once it has this answer: a reload that cuts the answer off makes
    /// Tauri send the command again.
    pub(super) async fn page_crashed(&self, window: &str, panic: &str) -> bool {
        tracing::error!(window, panic, "a window's page crashed");
        if window == SETTINGS_WINDOW {
            self.abandon_shortcut_capture().await;
        }
        let reload = self.page_reloads.begin(window, Instant::now());
        if reload {
            tracing::info!(window, "the crashed page is reloading");
        } else {
            tracing::error!(
                window,
                "the page crashed again right after a reload, so it stays frozen"
            );
        }
        reload
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{MIN_RELOAD_INTERVAL, PageReloads};

    #[test]
    fn a_page_that_crashes_again_right_after_a_reload_is_left_alone() {
        let reloads = PageReloads::default();
        let start = Instant::now();

        assert!(reloads.begin("settings", start));
        assert!(!reloads.begin("settings", start + Duration::from_secs(1)));
        assert!(
            reloads.begin("recording-bar", start + Duration::from_secs(1)),
            "each window has its own limit"
        );
    }

    #[test]
    fn a_refused_reload_does_not_postpone_the_next_one() {
        let reloads = PageReloads::default();
        let start = Instant::now();

        assert!(reloads.begin("settings", start));
        assert!(!reloads.begin("settings", start + MIN_RELOAD_INTERVAL / 2));
        assert!(reloads.begin("settings", start + MIN_RELOAD_INTERVAL));
    }
}
