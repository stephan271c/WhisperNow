use std::{collections::HashMap, fs, io, path::Path};

use whispernow_domain::VocabularyReplacement;

/// Starts each word in `tokens.txt`.
const WORD_START: char = '▁';

/// The pieces a transducer model writes words with, each with its place in `tokens.txt`. The
/// tokenizer learned its merges in that order.
pub(crate) struct WordPieces(HashMap<String, usize>);

impl WordPieces {
    pub(crate) fn read(tokens: &Path) -> io::Result<Self> {
        Ok(Self::parse(&fs::read_to_string(tokens)?))
    }

    fn parse(tokens: &str) -> Self {
        let pieces = tokens
            .lines()
            .filter_map(|line| line.rsplit_once(' '))
            .enumerate()
            .map(|(rank, (piece, _id))| (piece.to_owned(), rank));
        Self(pieces.collect())
    }

    /// The phrases to favour, as sherpa-onnx hotwords: spelled in pieces, with `/` in between.
    pub(crate) fn hotwords(&self, vocabulary: &[VocabularyReplacement]) -> String {
        let mut phrases: Vec<String> = Vec::new();
        for phrase in vocabulary.iter().filter_map(|rule| self.favoured(rule)) {
            if !phrases.contains(&phrase) {
                phrases.push(phrase);
            }
        }
        phrases.join("/")
    }

    /// A rule names a word the model gets wrong, so its replacement is favoured. The text it
    /// replaces is favoured only when the model can't write the replacement: Parakeet v2 has no
    /// `+`, so it has to write "C plus plus" for the rule to turn into "C++".
    fn favoured(&self, rule: &VocabularyReplacement) -> Option<String> {
        // A rule with a blank source never applies, and one with a blank replacement deletes words.
        if rule.has_blank_source() || rule.replacement.trim().is_empty() {
            return None;
        }
        let words = match self.spell(&rule.replacement) {
            // Everyday words have a piece of their own. The model writes them unaided, and
            // favouring "a lot" made it hear "uh" as "a".
            Some(words) if words.iter().all(|pieces| pieces.len() == 1) => return None,
            Some(words) => words,
            None => self.spell(&rule.source)?,
        };
        Some(words.concat().join(" "))
    }

    /// The pieces of each word, or `None` if the model has none for part of the phrase.
    /// sherpa-onnx also can't take a phrase with `/`, which ends it, or `:`, which starts a score.
    fn spell(&self, phrase: &str) -> Option<Vec<Vec<String>>> {
        if phrase.contains(['/', ':']) {
            return None;
        }
        let words: Vec<_> = phrase
            .split_whitespace()
            .map(|word| self.split(word))
            .collect();
        words
            .iter()
            .flatten()
            .all(|piece| self.0.contains_key(piece))
            .then_some(words)
    }

    /// `SentencePiece`'s BPE encoding: merges the neighbours whose merge was learned first until
    /// none is left.
    fn split(&self, word: &str) -> Vec<String> {
        let mut pieces: Vec<String> = std::iter::once(WORD_START)
            .chain(word.chars())
            .map(String::from)
            .collect();
        while let Some((_, first)) = pieces
            .windows(2)
            .enumerate()
            .filter_map(|(index, pair)| Some((*self.0.get(&pair.concat())?, index)))
            .min()
        {
            let second = pieces.remove(first + 1);
            pieces[first].push_str(&second);
        }
        pieces
    }
}

#[cfg(test)]
mod tests {
    use whispernow_domain::VocabularyReplacement;

    use super::WordPieces;

    fn hotwords(rules: &[(&str, &str)]) -> String {
        let pieces = WordPieces::parse(
            "<unk> 0\n▁p 1\nla 2\nus 3\nud 4\nude 5\n▁C 6\n▁pl 7\n▁plus 8\n▁ 9\nC 10\nl 11\na 12\n\
             u 13\nd 14\ne 15\np 16\ns 17\n/ 18\n: 19\n",
        );
        let rules = rules
            .iter()
            .map(|&(source, replacement)| VocabularyReplacement::new(source, replacement))
            .collect::<Vec<_>>();
        pieces.hotwords(&rules)
    }

    #[test]
    fn a_rule_favours_the_word_it_corrects_to() {
        assert_eq!(hotwords(&[("clawed", "Claude")]), "▁C la ude");
    }

    #[test]
    fn a_replacement_the_model_cannot_write_favours_the_text_it_replaces() {
        assert_eq!(hotwords(&[("C plus plus", "C++")]), "▁C ▁plus ▁plus");
        assert_eq!(hotwords(&[("C#", "C++")]), "");
    }

    #[test]
    fn phrases_sherpa_onnx_would_misread_are_left_out() {
        assert_eq!(hotwords(&[("a:b", "a/b"), ("laud", "aud:")]), "▁ la ud");
    }

    #[test]
    fn everyday_words_are_not_favoured() {
        assert_eq!(hotwords(&[("pus", "plus")]), "");
    }

    #[test]
    fn a_rule_that_deletes_words_or_never_applies_favours_nothing() {
        assert_eq!(hotwords(&[("us", " "), (" ", "Claude")]), "");
    }

    #[test]
    fn rules_with_one_replacement_favour_it_once() {
        let rules = [("clawed", "Claude"), ("clod", "Claude"), ("a", "Claud")];
        assert_eq!(hotwords(&rules), "▁C la ude/▁C la ud");
    }
}
