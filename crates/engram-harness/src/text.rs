//! Small text rules the adapters share.

/// Is this string safe to use as a single filesystem path component?
///
/// Session ids arrive from outside the process — hook event JSON on stdin and
/// MCP tool arguments — and are then joined into archive paths and used as
/// ledger keys. `Path::join` resolves `..` and lets an *absolute* string
/// replace the base entirely, so an unchecked id is an arbitrary-file
/// read/write/delete primitive rather than a naming inconvenience.
///
/// Claude Code emits UUIDs, so the accepted set is deliberately narrower than
/// "no separators": alphanumerics, `-`, `_`, and `.` — with any `..` run and
/// a leading `.` rejected so the result can never traverse or hide.
pub fn is_valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.starts_with('.')
        && !id.contains("..")
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
}

/// Invisible-format test shared by the terminal sanitizer
/// (`engram_storage::transcripts::sanitize_for_terminal`) and by adapters that
/// must match against raw (un-sanitized) record text.
pub fn is_invisible_format(c: char) -> bool {
    // Unicode's `Default_Ignorable_Code_Point` set, *minus* the bidi controls
    // (which `is_unsafe` marks with U+FFFD instead, because reordered text is
    // a forgery worth showing), *plus* a few characters that are not formally
    // ignorable but still render as blank.
    //
    // Defined by the Unicode property rather than by hand-picking characters
    // seen in an attack: the first version of this list was assembled from
    // observed payloads, and a review promptly found sixteen more. A
    // property-defined set has an end; "characters someone tried" does not.
    matches!(c,
        '\u{00ad}'                  // soft hyphen
        | '\u{034f}'                // combining grapheme joiner
        | '\u{115f}'..='\u{1160}'   // Hangul choseong/jungseong fillers
        | '\u{17b4}'..='\u{17b5}'   // Khmer inherent vowels
        | '\u{180b}'..='\u{180f}'   // Mongolian FVS 1-4 + vowel separator
        | '\u{200b}'..='\u{200d}'   // ZWSP, ZWNJ, ZWJ
        | '\u{2060}'..='\u{206f}'   // word joiner, invisible ops, deprecated
        | '\u{2800}'                // braille pattern blank
        | '\u{3164}'                // Hangul filler
        | '\u{fe00}'..='\u{fe0f}'   // variation selectors
        | '\u{feff}'                // BOM / ZWNBSP
        | '\u{ffa0}'                // halfwidth Hangul filler
        | '\u{fff0}'..='\u{fff8}'   // unassigned, formally ignorable
        | '\u{0600}'..='\u{0605}'   // Arabic number signs
        | '\u{06dd}'                // Arabic end of ayah
        | '\u{070f}'                // Syriac abbreviation mark
        | '\u{08e2}'                // Arabic disputed end of ayah
        | '\u{0890}'..='\u{0891}'   // Arabic pound/piastre mark above
        | '\u{110bd}'               // Kaithi number sign
        | '\u{110cd}'               // Kaithi number sign above
        | '\u{13430}'..='\u{1343f}' // Egyptian format controls
        | '\u{1bca0}'..='\u{1bca3}' // shorthand format controls
        | '\u{1d173}'..='\u{1d17a}' // musical formatting
        | '\u{e0000}'..='\u{e0fff}' // tags + variation selectors supplement
    )
}

/// Truncate on a char boundary, appending an ellipsis when shortened.
pub fn truncate_chars(s: &str, max: usize) -> String {
    let trimmed = s.trim();
    // The byte offset of the char after the first `max`, if there is one.
    let Some((end, _)) = trimmed.char_indices().nth(max) else {
        return trimmed.to_string();
    };
    let cut = trimmed[..end].trim_end();
    let mut out = String::with_capacity(cut.len() + '…'.len_utf8());
    out.push_str(cut);
    out.push('…');
    out
}

/// Collapse a value to a single-line preview.
pub fn first_line_preview(s: &str, max: usize) -> Option<String> {
    let line = s.lines().find(|l| !l.trim().is_empty())?;
    Some(truncate_chars(line, max))
}

/// The first non-empty string among `keys` of a tool call's arguments, as a
/// short target.
///
/// Adapters list the keys in descending order of specificity; a tool with
/// none of them gets no target rather than a dump of its arguments, which
/// would bring back the payload volume the parsers exist to strip.
pub fn first_target(input: &serde_json::Value, keys: &[&str]) -> Option<String> {
    keys.iter()
        .filter_map(|key| input.get(key)?.as_str())
        .map(str::trim)
        .find(|v| !v.is_empty())
        .map(|v| truncate_chars(v, 120))
}
