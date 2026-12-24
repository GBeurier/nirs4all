//! YAML recipes, without the plain scalars that YAML 1.1 and 1.2 readers decode differently.

use std::collections::HashMap;

use serde::Deserialize;

const BOOLEAN_WORDS: &str = "yes Yes YES no No NO on On ON off Off OFF";

/// A document whose one-line texts still point into the source.
#[derive(Deserialize)]
#[serde(untagged)]
enum Node<'a> {
    Text(&'a str),
    #[serde(borrow)]
    List(Vec<Node<'a>>),
    Map(HashMap<Key<'a>, Node<'a>>),
    #[allow(dead_code)] // Matched, never read.
    Other(serde_yaml::Value),
}

#[derive(Deserialize, PartialEq, Eq, Hash)]
#[serde(untagged)]
enum Key<'a> {
    Text(&'a str),
    Other(serde_yaml::Value),
}

pub(crate) fn parse(input: &str) -> Result<serde_json::Value, String> {
    let value = serde_yaml::from_str::<serde_yaml::Value>(input).map_err(|e| e.to_string())?;
    check(
        &serde_yaml::from_str(input).map_err(|e| e.to_string())?,
        input,
    )?;
    serde_json::to_value(value).map_err(|e| format!("could not normalize YAML to JSON value: {e}"))
}

fn check(node: &Node, input: &str) -> Result<(), String> {
    match node {
        Node::Text(text) => check_text(text, input),
        Node::List(items) => items.iter().try_for_each(|item| check(item, input)),
        Node::Map(entries) => entries.iter().try_for_each(|(key, item)| {
            if let Key::Text(text) = key {
                check_text(text, input)?;
            }
            check(item, input)
        }),
        Node::Other(_) => Ok(()),
    }
}

fn check_text(text: &str, input: &str) -> Result<(), String> {
    // The byte before the text tells a plain scalar from a quoted one.
    let before = &input[..text.as_ptr() as usize - input.as_ptr() as usize];
    if !is_ambiguous(text) || before.ends_with(['"', '\'']) || before.trim_end().ends_with("!!str")
    {
        return Ok(());
    }
    Err(format!(
        "ambiguous YAML value '{text}': write a number in plain decimal digits, \
         a Boolean as true or false, and a text in quotes"
    ))
}

fn is_ambiguous(text: &str) -> bool {
    let number = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
    let digits = |part: &str| part.bytes().all(|b| b == b'_' || b.is_ascii_digit());
    let sixty =
        |part: &str| digits(part) && part.len() < 3 && part.parse().is_ok_and(|n: u8| n < 60);
    let mut parts = whole.split(':');
    BOOLEAN_WORDS.split(' ').any(|word| word == text)
        || number.starts_with(|c: char| c.is_ascii_digit())
            && parts.next().is_some_and(digits)
            && parts.all(sixty)
            && digits(fraction)
            && (number.contains(['_', ':'])
                || number.len() > 1 && number.starts_with('0') && number == whole)
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn ambiguous_plain_scalars_are_refused_and_exact_texts_are_kept() {
        for text in [
            "010", "-010", "+07", "08", "1_000", "1_0.5", "1.0_5", "1:30", "1:30:45", "1:30.5",
            "yes", "No", "ON", "off",
        ] {
            for document in [
                format!("a: {text}"),
                format!("a: [1, {text}]"),
                format!("- {{b: {text}}} # note"),
                format!("{text}: 1"),
                format!("a: &x {text}\nb: *x"),
            ] {
                let error = parse(&document).unwrap_err();
                let expected = format!("ambiguous YAML value '{text}': write a number");
                assert!(error.contains(&expected), "{document}: {error}");
            }
            for document in [
                format!("a: '{text}'"),
                format!("a: \"{text}\" # {text}"),
                format!("a: !!str {text}"),
                format!("a: >-\n  {text}"),
            ] {
                assert_eq!(parse(&document).unwrap()["a"], text, "{document}");
            }
        }
        for text in [
            "2026-12-24",
            "2026-12-24 10:30:00",
            "10:75",
            "1.2.3_4",
            "n4m.SNV",
            "a_1",
            "y",
            "yEs",
            "x: '1_0'",
        ] {
            assert!(parse(&format!("- {text}")).is_ok(), "{text}");
        }
        let numbers =
            parse("[0, 10, -3, 0.5, 01.5, 1e3, true, null, {1: 2}, 18446744073709551615]");
        assert_eq!(
            numbers.unwrap().to_string(),
            r#"[0,10,-3,0.5,1.5,1000.0,true,null,{"1":2},18446744073709551615]"#
        );
    }
}
