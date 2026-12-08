//! Memory-efficient flat arena-based Trie (zero external dependencies).

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

/// Threshold below which linear scan beats binary search due to CPU cache & branch prediction.
const LINEAR_SCAN_THRESHOLD: usize = 8;

/// A single node in the arena-allocated Trie.
#[derive(Debug, Clone, Default)]
struct TrieNode {
    /// Sorted list of `(character, child_node_index)` pairs.
    children: Vec<(char, u32)>,
    is_word: bool,
}

impl TrieNode {
    #[inline]
    fn find_child(&self, ch: char) -> Option<usize> {
        if self.children.len() <= LINEAR_SCAN_THRESHOLD {
            for &(c, idx) in &self.children {
                if c == ch {
                    return Some(idx as usize);
                }
                if c > ch {
                    return None;
                }
            }
            None
        } else {
            self.children
                .binary_search_by_key(&ch, |&(c, _)| c)
                .ok()
                .and_then(|pos| self.children.get(pos))
                .map(|&(_, child)| child as usize)
        }
    }
}

/// Compact, arena-based Prefix Tree (Trie) for Thai dictionary lookups.
///
/// All nodes live in a contiguous `Vec<TrieNode>` indexed by `u32`, minimizing
/// heap fragmentation and RAM usage.
#[derive(Debug, Clone)]
pub struct Trie {
    nodes: Vec<TrieNode>,
    word_count: usize,
}

impl Default for Trie {
    fn default() -> Self {
        Self::new()
    }
}

impl Trie {
    /// Creates an empty Trie with a root node.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            word_count: 0,
        }
    }

    /// Creates an empty Trie pre-allocating space for `node_capacity` nodes.
    #[must_use]
    pub fn with_capacity(node_capacity: usize) -> Self {
        let mut nodes = Vec::with_capacity(node_capacity.max(1));
        nodes.push(TrieNode::default());
        Self {
            nodes,
            word_count: 0,
        }
    }

    /// Builds a Trie from an iterator of string slices or owned strings.
    #[must_use]
    pub fn from_words<I, S>(words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut trie = Self::new();
        for word in words {
            trie.insert(word.as_ref());
        }
        trie
    }

    /// Parses a newline-delimited word list (ignoring empty lines and `#` comments).
    #[must_use]
    pub fn from_str_lines(content: &str) -> Self {
        let mut trie = Self::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            trie.insert(trimmed);
        }
        trie
    }

    /// Loads a newline-delimited dictionary file from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut trie = Self::new();
        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            trie.insert(trimmed);
        }
        Ok(trie)
    }

    /// Inserts `word` into the Trie. Empty strings are ignored.
    ///
    /// Returns `true` if the word was newly inserted, or `false` if it already existed.
    pub fn insert(&mut self, word: &str) -> bool {
        if word.is_empty() {
            return false;
        }

        let mut node_idx: usize = 0;
        for ch in word.chars() {
            let search_res = match self.nodes.get(node_idx) {
                Some(node) => node.children.binary_search_by_key(&ch, |&(c, _)| c),
                None => return false,
            };

            match search_res {
                Ok(pos) => {
                    if let Some(&(_, child_idx)) =
                        self.nodes.get(node_idx).and_then(|n| n.children.get(pos))
                    {
                        node_idx = child_idx as usize;
                    } else {
                        return false;
                    }
                }
                Err(insert_pos) => {
                    let next_idx = self.nodes.len();
                    if next_idx > u32::MAX as usize {
                        return false;
                    }
                    self.nodes.push(TrieNode::default());
                    if let Some(node) = self.nodes.get_mut(node_idx) {
                        node.children.insert(insert_pos, (ch, next_idx as u32));
                    }
                    node_idx = next_idx;
                }
            }
        }

        if let Some(node) = self.nodes.get_mut(node_idx) {
            if !node.is_word {
                node.is_word = true;
                self.word_count += 1;
                return true;
            }
        }
        false
    }

    /// Removes `word` from the Trie (lazy unmark).
    ///
    /// Returns `true` if the word existed and was removed.
    pub fn remove(&mut self, word: &str) -> bool {
        if word.is_empty() {
            return false;
        }

        let mut node_idx: usize = 0;
        for ch in word.chars() {
            let next = self
                .nodes
                .get(node_idx)
                .and_then(|node| node.find_child(ch));

            match next {
                Some(idx) => node_idx = idx,
                None => return false,
            }
        }

        if let Some(node) = self.nodes.get_mut(node_idx) {
            if node.is_word {
                node.is_word = false;
                self.word_count = self.word_count.saturating_sub(1);
                return true;
            }
        }
        false
    }

    /// Returns `true` if `word` is present in the Trie.
    #[must_use]
    pub fn contains(&self, word: &str) -> bool {
        if word.is_empty() {
            return false;
        }

        let mut node_idx: usize = 0;
        for ch in word.chars() {
            let next = self
                .nodes
                .get(node_idx)
                .and_then(|node| node.find_child(ch));

            match next {
                Some(idx) => node_idx = idx,
                None => return false,
            }
        }

        self.nodes.get(node_idx).is_some_and(|node| node.is_word)
    }

    /// Returns a zero-copy iterator yielding `(byte_end, word_slice)` for all
    /// dictionary words that are prefixes of `text`.
    #[must_use]
    pub fn prefix_matches<'a>(&'a self, text: &'a str) -> PrefixMatchIter<'a> {
        PrefixMatchIter {
            trie: self,
            text,
            chars: text.char_indices(),
            node_idx: 0,
            done: false,
        }
    }

    /// Returns the number of stored words.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.word_count
    }

    /// Returns `true` if the Trie contains no words.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.word_count == 0
    }

    /// Returns the total number of allocated nodes in the arena.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Dictionary words within Levenshtein distance `max_dist` of `word`
    /// (counted in `char`s), sorted by distance then word.
    ///
    /// Walks the trie once, keeping one edit-distance row per node and pruning
    /// a branch as soon as its row minimum exceeds `max_dist`.
    #[must_use]
    pub fn fuzzy_search(&self, word: &str, max_dist: usize) -> Vec<(String, usize)> {
        let target: Vec<char> = word.chars().collect();
        let first_row: Vec<usize> = (0..=target.len()).collect();
        let mut out = Vec::new();
        let mut prefix = String::new();
        if let Some(root) = self.nodes.first() {
            for &(ch, child) in &root.children {
                self.fuzzy_walk(
                    child as usize,
                    ch,
                    &target,
                    &first_row,
                    max_dist,
                    &mut prefix,
                    &mut out,
                );
            }
        }
        out.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn fuzzy_walk(
        &self,
        node_idx: usize,
        ch: char,
        target: &[char],
        prev_row: &[usize],
        max_dist: usize,
        prefix: &mut String,
        out: &mut Vec<(String, usize)>,
    ) {
        let Some(node) = self.nodes.get(node_idx) else {
            return;
        };
        let mut row = Vec::with_capacity(prev_row.len());
        row.push(prev_row.first().copied().unwrap_or(0) + 1);
        for (i, &tc) in target.iter().enumerate() {
            let insert = row.get(i).copied().unwrap_or(usize::MAX - 1) + 1;
            let delete = prev_row.get(i + 1).copied().unwrap_or(usize::MAX - 1) + 1;
            let replace =
                prev_row.get(i).copied().unwrap_or(usize::MAX - 1) + usize::from(tc != ch);
            row.push(insert.min(delete).min(replace));
        }
        prefix.push(ch);
        if let Some(&dist) = row.last() {
            if node.is_word && dist <= max_dist {
                out.push((prefix.clone(), dist));
            }
        }
        if row.iter().copied().min().unwrap_or(usize::MAX) <= max_dist {
            for &(next_ch, child) in &node.children {
                self.fuzzy_walk(child as usize, next_ch, target, &row, max_dist, prefix, out);
            }
        }
        prefix.pop();
    }
}

/// Zero-copy iterator over all dictionary words matching a prefix of a `&str`.
pub struct PrefixMatchIter<'a> {
    trie: &'a Trie,
    text: &'a str,
    chars: std::str::CharIndices<'a>,
    node_idx: usize,
    done: bool,
}

impl<'a> Iterator for PrefixMatchIter<'a> {
    type Item = (usize, &'a str);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        for (byte_idx, ch) in self.chars.by_ref() {
            let next = self
                .trie
                .nodes
                .get(self.node_idx)
                .and_then(|node| node.find_child(ch));

            match next {
                Some(idx) => {
                    self.node_idx = idx;
                    if self.trie.nodes.get(idx).is_some_and(|n| n.is_word) {
                        let byte_end = byte_idx + ch.len_utf8();
                        if let Some(slice) = self.text.get(..byte_end) {
                            return Some((byte_end, slice));
                        }
                    }
                }
                None => {
                    self.done = true;
                    return None;
                }
            }
        }

        self.done = true;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_contains_and_remove_work() {
        let mut trie = Trie::new();
        assert!(trie.is_empty());
        assert!(!trie.insert(""));

        assert!(trie.insert("ภาษา"));
        assert!(!trie.insert("ภาษา"));
        assert!(trie.insert("ภาษาไทย"));
        assert!(trie.insert("ไทย"));

        assert_eq!(trie.len(), 3);
        assert!(trie.contains("ภาษา"));
        assert!(trie.contains("ภาษาไทย"));
        assert!(!trie.contains("ภาษ"));

        assert!(trie.remove("ภาษา"));
        assert!(!trie.contains("ภาษา"));
        assert!(trie.contains("ภาษาไทย"));
        assert_eq!(trie.len(), 2);
    }

    #[test]
    fn prefix_matches_yields_all_utf8_safe_prefixes() {
        let trie = Trie::from_words(["ตา", "ตาก", "ตากลม", "ลม"]);
        let matches: Vec<&str> = trie
            .prefix_matches("ตากลมมาก")
            .map(|(_, word)| word)
            .collect();
        assert_eq!(matches, vec!["ตา", "ตาก", "ตากลม"]);
    }

    #[test]
    fn from_str_lines_ignores_comments_and_blanks() {
        let raw = "# comment\n\n  สวัสดี \nครับ\n";
        let trie = Trie::from_str_lines(raw);
        assert_eq!(trie.len(), 2);
        assert!(trie.contains("สวัสดี"));
        assert!(trie.contains("ครับ"));
    }

    #[test]
    fn fuzzy_search_finds_close_words() {
        let trie = Trie::from_words(["สวัสดี", "สวัสดิ์", "ครับ", "คราบ", "ไทย"]);
        let hits = trie.fuzzy_search("สวัสดื", 1);
        assert_eq!(hits, vec![("สวัสดี".to_string(), 1)]);
        let hits = trie.fuzzy_search("ครับ", 1);
        assert_eq!(hits.first(), Some(&("ครับ".to_string(), 0)));
        assert!(hits.contains(&("คราบ".to_string(), 1)));
        assert!(trie.fuzzy_search("ไทย", 0).len() == 1);
        assert!(trie.fuzzy_search("zzzz", 1).is_empty());
    }
}
