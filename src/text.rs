//! Splits long input into utterances the model handles well (the reference text, the target text
//! and the generated audio share a 2,048-position context): sentence boundaries first, then
//! clause boundaries, then words, packing pieces up to a size budget.

pub fn chunks(text: &str, max_chars: usize) -> Vec<String> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut sentences: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let end = matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '؟' | '।' | '…')
            && chars.get(i + 1).map_or(true, |n| n.is_whitespace() || !n.is_ascii());
        if end {
            let s = cur.trim().to_string();
            if !s.is_empty() { sentences.push(s); }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() { sentences.push(cur.trim().to_string()); }
    // split over-long sentences at clause marks, then words
    let mut pieces = Vec::new();
    for s in sentences {
        if s.chars().count() <= max_chars { pieces.push(s); continue; }
        let mut part = String::new();
        for c in s.chars() {
            part.push(c);
            if matches!(c, ',' | ';' | ':' | '，' | '；' | '、') && part.chars().count() >= max_chars / 3 {
                pieces.push(part.trim().to_string());
                part.clear();
            }
        }
        if !part.trim().is_empty() { pieces.push(part.trim().to_string()); }
    }
    let mut words_split = Vec::new();
    for p in pieces {
        if p.chars().count() <= max_chars { words_split.push(p); continue; }
        let mut part = String::new();
        for w in p.split(' ') {
            if !part.is_empty() && part.chars().count() + 1 + w.chars().count() > max_chars {
                words_split.push(std::mem::take(&mut part));
            }
            if !part.is_empty() { part.push(' '); }
            part.push_str(w);
            // scripts without spaces (zh/ja/th): hard cut
            while part.chars().count() > max_chars {
                let head: String = part.chars().take(max_chars).collect();
                let tail: String = part.chars().skip(max_chars).collect();
                words_split.push(head);
                part = tail;
            }
        }
        if !part.is_empty() { words_split.push(part); }
    }
    // pack
    let mut out: Vec<String> = Vec::new();
    for p in words_split {
        match out.last_mut() {
            Some(last) if last.chars().count() + 1 + p.chars().count() <= max_chars => { last.push(' '); last.push_str(&p); }
            _ => out.push(p),
        }
    }
    out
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
    }
}
