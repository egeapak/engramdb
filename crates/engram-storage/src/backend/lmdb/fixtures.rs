//! Generated rows and vectors the LMDB tests share.

use chrono::{DateTime, Duration, TimeZone, Utc};

use crate::index::conversations::ConversationRow;

pub(super) const DIMS: usize = 32;

/// A fixed pseudo-random sequence.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub(super) fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 31) as f64
    }

    pub(super) fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

pub(super) fn at(day: i64, nanos: u32) -> DateTime<Utc> {
    Utc.timestamp_opt(1_780_000_000 + day * 86_400, nanos)
        .single()
        .unwrap()
}

/// `n` unit vectors scattered around the given centers.
pub(super) fn vectors(rng: &mut Rng, centers: &[Vec<f32>], n: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|_| {
            let c = rng.pick(centers);
            let mut v: Vec<f32> = c
                .iter()
                .map(|x| x + (rng.unit() as f32 - 0.5) * 0.6)
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            v
        })
        .collect()
}

/// One generated conversation row.
pub(super) fn conversation(
    rng: &mut Rng,
    i: usize,
    digest: Vec<f32>,
    summary: Option<Vec<f32>>,
) -> ConversationRow {
    let ended = (!i.is_multiple_of(7)).then(|| at(i as i64, (i * 1_000) as u32));
    ConversationRow {
        session_id: format!("s-{i:03}"),
        project_id: "p".into(),
        cwd: i.is_multiple_of(2).then(|| format!("/work/ünï {i}")),
        git_branch: i.is_multiple_of(3).then(|| "main".into()),
        started_at: ended.map(|e| e - Duration::minutes(30)),
        ended_at: ended,
        indexed_at: at(500, 7),
        user_turns: rng.below(50) as u32,
        assistant_turns: rng.below(50) as u32,
        first_prompt: (!i.is_multiple_of(4)).then(|| format!("prompt \"{i}\"")),
        indexed_chars: rng.below(60_000) as u32,
        indexed_complete: !i.is_multiple_of(5),
        digest_sha256: format!("{:064x}", rng.next()),
        summary: summary.as_ref().map(|_| format!("summary {i}")),
        summary_updated_at: summary.as_ref().map(|_| at(501, 9)),
        digest_vec: digest,
        summary_vec: summary,
    }
}
