//! Splits long input into utterances the model handles well (the reference text, the target text
//! and the generated audio share a 2,048-position context): sentence boundaries first, then
//! clause boundaries, then words, packing pieces up to a size budget. Pieces are contiguous spans
//! of the (whitespace-normalised) input, so packing them back never inserts or drops characters
//! (no spaces appear between Chinese or Japanese sentences that had none).

pub fn chunks(text: &str, max_chars: usize) -> Vec<String> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let len = |s: &str| s.trim().chars().count();
    let mut sentences: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let end = matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '؟' | '।' | '…')
            && chars.get(i + 1).is_none_or(|n| n.is_whitespace() || !n.is_ascii());
        if end {
            sentences.push(std::mem::take(&mut cur));
        }
    }
    sentences.push(cur);
    // split over-long sentences at clause marks, then words
    let mut pieces = Vec::new();
    for s in sentences {
        if len(&s) <= max_chars { pieces.push(s); continue; }
        let mut part = String::new();
        for c in s.chars() {
            part.push(c);
            if matches!(c, ',' | ';' | ':' | '，' | '；' | '、') && len(&part) >= max_chars / 3 {
                pieces.push(std::mem::take(&mut part));
            }
        }
        pieces.push(part);
    }
    let mut words_split = Vec::new();
    for p in pieces {
        if len(&p) <= max_chars { words_split.push(p); continue; }
        let mut part = String::new();
        for (k, w) in p.split(' ').enumerate() {
            let sep = if k > 0 { " " } else { "" };
            if len(&part) > 0 && part.chars().count() + sep.len() + w.chars().count() > max_chars {
                words_split.push(std::mem::take(&mut part));
            }
            part.push_str(sep);
            part.push_str(w);
            // scripts without spaces (zh/ja/th): hard cut
            while len(&part) > max_chars {
                let t: Vec<char> = part.trim().chars().collect();
                words_split.push(t[..max_chars].iter().collect());
                part = t[max_chars..].iter().collect();
            }
        }
        words_split.push(part);
    }
    // pack contiguous pieces
    let mut out: Vec<String> = Vec::new();
    for p in words_split {
        match out.last_mut() {
            Some(last) if len(last) + p.trim_end().chars().count() <= max_chars => last.push_str(&p),
            _ => out.push(p),
        }
    }
    out.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

#[cfg(test)]
mod tests {
    use super::chunks;
    #[test]
    fn packs_sentences() {
        let c = chunks("One. Two! Three? Four.", 10);
        assert_eq!(c, vec!["One. Two!", "Three?", "Four."]);
        let c = chunks("A long sentence, with a clause, and more words here", 20);
        assert!(c.iter().all(|p| p.chars().count() <= 20), "{c:?}");
        assert_eq!(chunks("你好世界你好世界你好世界", 5).len(), 3);
        assert_eq!(chunks("Version 1.5 works.", 100), vec!["Version 1.5 works."]);
        assert_eq!(chunks("今日は晴れです。明日も晴れです。", 100), vec!["今日は晴れです。明日も晴れです。"]);
        assert_eq!(chunks("  Hello   there.  ", 100), vec!["Hello there."]);
    }
}
