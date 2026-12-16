//! Handoff names in the `adjective-verbing-noun` form (`fuzzy-sleeping-peach`),
//! made from word lists in the binary (plan D2).

use std::collections::HashSet;

const ADJECTIVES: &[&str] = &[
    "amber",
    "ancient",
    "autumn",
    "billowing",
    "bitter",
    "bold",
    "brave",
    "breezy",
    "bright",
    "brisk",
    "calm",
    "candid",
    "clever",
    "cosmic",
    "crimson",
    "crisp",
    "curly",
    "dapper",
    "daring",
    "dusty",
    "eager",
    "early",
    "fancy",
    "fierce",
    "fluffy",
    "frosty",
    "fuzzy",
    "gentle",
    "gilded",
    "glossy",
    "golden",
    "graceful",
    "grumpy",
    "hazy",
    "hidden",
    "humble",
    "icy",
    "jolly",
    "kind",
    "lively",
    "lucky",
    "mellow",
    "merry",
    "misty",
    "modest",
    "nimble",
    "noble",
    "odd",
    "patient",
    "plucky",
    "polished",
    "proud",
    "quiet",
    "rapid",
    "rustic",
    "shiny",
    "silent",
    "silver",
    "sleepy",
    "smooth",
    "snowy",
    "spicy",
    "steady",
    "stormy",
    "sunny",
    "swift",
    "tidy",
    "tiny",
    "velvet",
    "vivid",
    "wandering",
    "warm",
    "wild",
    "wise",
    "witty",
    "zesty",
];

const VERBS: &[&str] = &[
    "baking",
    "blinking",
    "bouncing",
    "brewing",
    "building",
    "chasing",
    "climbing",
    "crafting",
    "dancing",
    "dashing",
    "digging",
    "diving",
    "drawing",
    "dreaming",
    "drifting",
    "fishing",
    "floating",
    "flying",
    "folding",
    "gliding",
    "growing",
    "hiking",
    "hopping",
    "humming",
    "jumping",
    "juggling",
    "knitting",
    "laughing",
    "leaping",
    "listening",
    "mapping",
    "marching",
    "mending",
    "painting",
    "planting",
    "playing",
    "pondering",
    "reading",
    "resting",
    "riding",
    "roaming",
    "rolling",
    "rowing",
    "running",
    "sailing",
    "singing",
    "skating",
    "sketching",
    "sleeping",
    "spinning",
    "sprinting",
    "swimming",
    "swinging",
    "thinking",
    "tinkering",
    "wandering",
    "watching",
    "weaving",
    "whistling",
    "writing",
];

const NOUNS: &[&str] = &[
    "acorn", "anchor", "apple", "badger", "beacon", "birch", "biscuit", "breeze", "brook",
    "cactus", "canyon", "cedar", "cherry", "cloud", "comet", "coral", "cricket", "dolphin", "dune",
    "falcon", "fern", "fig", "forest", "fox", "garden", "glacier", "harbor", "hazel", "heron",
    "island", "kettle", "lantern", "lemon", "lily", "maple", "meadow", "meteor", "moss", "nebula",
    "otter", "owl", "panda", "peach", "pebble", "pine", "plum", "pond", "quartz", "rabbit",
    "raven", "reef", "river", "robin", "sparrow", "spruce", "summit", "thistle", "tulip", "walrus",
    "willow",
];

/// A new name that `taken` does not hold. After many random draws that are
/// all taken, a number is added (`fuzzy-sleeping-peach-2`).
pub fn new_name(taken: &HashSet<String>) -> String {
    let mut last = String::new();
    for _ in 0..64 {
        // The random tail of a v7 UUID (62 bits): no new dependency for a
        // name that only needs to look varied.
        let bytes = uuid::Uuid::now_v7().into_bytes();
        let mut r = u64::from_be_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let mut pick = |words: &[&'static str]| {
            let w = words[(r % words.len() as u64) as usize];
            r /= words.len() as u64;
            w
        };
        last = format!("{}-{}-{}", pick(ADJECTIVES), pick(VERBS), pick(NOUNS));
        if !taken.contains(&last) {
            return last;
        }
    }
    (2..)
        .map(|n| format!("{last}-{n}"))
        .find(|n| !taken.contains(n))
        .expect("an unbounded range always finds a free name")
}

/// Whether `s` has the shape of a generated name: lowercase words joined by
/// `-`, at least three of them.
pub fn looks_like_name(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    parts.len() >= 3
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_have_three_words_and_avoid_taken_ones() {
        let name = new_name(&HashSet::new());
        assert!(looks_like_name(&name), "{name}");
        assert_eq!(name.split('-').count(), 3);
        // Every name taken: a number is added.
        let mut all = HashSet::new();
        for a in ADJECTIVES {
            for v in VERBS {
                for n in NOUNS {
                    all.insert(format!("{a}-{v}-{n}"));
                }
            }
        }
        let name = new_name(&all);
        assert!(name.ends_with("-2"), "{name}");
        assert!(!looks_like_name("Fuzzy-peach"));
        assert!(!looks_like_name("0190a1b2"));
    }

    #[test]
    fn the_word_lists_hold_no_duplicates_or_dashes() {
        for list in [ADJECTIVES, VERBS, NOUNS] {
            let set: HashSet<_> = list.iter().collect();
            assert_eq!(set.len(), list.len());
            assert!(list.iter().all(|w| looks_like_name(&format!("{w}-a-b"))));
        }
    }
}
