/// Whole-segment phrases Whisper produces for silence or noise, compared case-insensitively
/// without trailing punctuation.
const SILENCE_HALLUCINATIONS: &[&str] = &[
    "thank you for watching",
    "thanks for watching",
    "thank you so much for watching",
    "thank you for watching and see you next time",
    "thanks for watching and see you next time",
    "please subscribe",
    "like and subscribe",
    "subtitles by the amara.org community",
    "[blank_audio]",
    "[silence]",
    "[music]",
    "(music)",
];

const SENTENCE_ENDINGS: &[char] = &['.', '!', '?', '…', '。', '！', '？'];
const CLOSING_MARKS: &[char] = &['"', '\'', ')', ']', '”', '’', '»'];

fn is_silence_hallucination(text: &str) -> bool {
    let normalized = text
        .trim()
        .trim_end_matches(|character: char| {
            SENTENCE_ENDINGS.contains(&character) || character.is_whitespace()
        })
        .to_lowercase();
    SILENCE_HALLUCINATIONS.contains(&normalized.as_str())
}

/// Joins segment texts with single spaces, dropping blank segments and silence hallucinations.
/// A segment that continues a sentence starts in lower case unless its first word is `I` or an
/// acronym.
#[must_use]
pub fn join_segment_texts<'text>(texts: impl IntoIterator<Item = &'text str>) -> String {
    let mut joined = String::new();
    for text in texts
        .into_iter()
        .map(str::trim)
        .filter(|text| !text.is_empty() && !is_silence_hallucination(text))
    {
        if joined.is_empty() {
            joined.push_str(text);
            continue;
        }
        let continues_sentence = !joined
            .trim_end_matches(CLOSING_MARKS)
            .ends_with(SENTENCE_ENDINGS);
        joined.push(' ');
        if continues_sentence && !keeps_capital(text) {
            let mut characters = text.chars();
            if let Some(first) = characters.next() {
                joined.extend(first.to_lowercase());
                joined.push_str(characters.as_str());
            }
        } else {
            joined.push_str(text);
        }
    }
    joined
}

fn keeps_capital(text: &str) -> bool {
    let word = text
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .trim_end_matches(|character: char| !character.is_alphanumeric());
    if word == "I" || word.starts_with("I'") || word.starts_with("I’") {
        return true;
    }
    let mut letters = word.chars().filter(|character| character.is_alphabetic());
    letters.clone().count() >= 2 && letters.all(char::is_uppercase)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::join_segment_texts;

    #[test]
    fn shared_segment_join_cases() {
        let cases: BTreeMap<String, (Vec<String>, String)> = serde_json::from_str(include_str!(
            "../../../../training/tests/fixtures/segment_joins.json"
        ))
        .expect("segment join fixtures");
        for (name, (texts, expected)) in cases {
            assert_eq!(
                join_segment_texts(texts.iter().map(String::as_str)),
                expected,
                "{name}"
            );
        }
    }
}
