//! Text to vector: tokenization, the encoder, pooling and normalization, with
//! the same settings fastembed applies (`fastembed::common::load_tokenizer`,
//! `fastembed::pooling::mean`, `fastembed::common::normalize`), so a vector
//! from here is comparable with one from the ONNX Runtime path.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use tokenizers::{AddedToken, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

use crate::bert::Bert;

/// How token vectors become one text vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// Mean of the token vectors under the attention mask (MiniLM).
    Mean,
    /// The first token's vector (`[CLS]`).
    Cls,
}

/// A loaded embedding model.
pub struct Embedder {
    bert: Bert,
    tokenizer: Tokenizer,
    pooling: Pooling,
}

/// The files of one model directory (HuggingFace layout).
pub struct ModelFiles<'a> {
    pub onnx: &'a Path,
    pub config: &'a Path,
    pub tokenizer: &'a Path,
    pub tokenizer_config: &'a Path,
    pub special_tokens_map: &'a Path,
}

impl Embedder {
    pub fn load(files: &ModelFiles<'_>, max_tokens: usize, pooling: Pooling) -> Result<Self> {
        let bert = Bert::load(files.onnx, files.config)?;
        let tokenizer = load_tokenizer(files, max_tokens)?;
        Ok(Self {
            bert,
            tokenizer,
            pooling,
        })
    }

    pub fn dimensions(&self) -> usize {
        self.bert.hidden_size()
    }

    pub fn bert(&self) -> &Bert {
        &self.bert
    }

    /// Sets the number of threads one call uses.
    pub fn set_threads(&mut self, threads: usize) {
        self.bert.set_threads(threads);
    }

    /// How many tokens `text` embeds as (after truncation, with the
    /// special tokens).
    pub fn token_count(&self, text: &str) -> Result<usize> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow!("tokenize: {e}"))?;
        Ok(enc.get_attention_mask().iter().filter(|&&v| v != 0).count())
    }

    /// Embeds `texts`. Each text runs at its own length with its own
    /// quantization ranges, so its vector does not depend on the other
    /// texts; they are grouped into runs of at most [`MAX_TOKENS_PER_RUN`]
    /// tokens to bound the working memory.
    pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // One text at a time on this thread: `encode_batch` runs on rayon's
        // global pool, whose threads then spin on the same cores as the
        // forward pass's team. Starting that pool made a model's first call
        // take 10 to 50 ms instead of 1.5; tokenizing costs about 0.1 ms
        // per document either way. `run` pads the texts itself.
        let enc = texts
            .iter()
            .map(|t| self.tokenizer.encode(*t, true))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| anyhow!("tokenize: {e}"))?;
        let len =
            |e: &tokenizers::Encoding| e.get_attention_mask().iter().filter(|&&v| v != 0).count();
        let mut out = Vec::with_capacity(enc.len());
        let mut i = 0;
        while i < enc.len() {
            // One run: texts while the token total stays within the budget
            // (always at least one text).
            let mut j = i + 1;
            let mut tokens = len(&enc[i]);
            while j < enc.len() && tokens + len(&enc[j]) <= MAX_TOKENS_PER_RUN {
                tokens += len(&enc[j]);
                j += 1;
            }
            out.extend(self.run(&enc[i..j])?);
            i = j;
        }
        Ok(out)
    }

    fn run(&self, enc: &[tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        let batch = enc.len();
        let seq = enc.iter().map(|e| e.len()).max().unwrap_or(0);
        let mut ids = vec![0u32; batch * seq];
        let mut types = vec![0u32; batch * seq];
        let mut mask = vec![0u32; batch * seq];
        for (b, e) in enc.iter().enumerate() {
            let n = e.len();
            ids[b * seq..b * seq + n].copy_from_slice(e.get_ids());
            types[b * seq..b * seq + n].copy_from_slice(e.get_type_ids());
            mask[b * seq..b * seq + n].copy_from_slice(e.get_attention_mask());
        }
        let hidden = self.bert.forward(batch, seq, &ids, &types, &mask)?;
        Ok(pool(
            &hidden,
            batch,
            seq,
            self.dimensions(),
            &mask,
            self.pooling,
        ))
    }
}

/// Most tokens embedded in one forward pass. The pass's buffers take about
/// 10 KiB per token (MiniLM), so a run holds at most ~20 MiB however many
/// texts a call hands over.
pub const MAX_TOKENS_PER_RUN: usize = 2048;

pub fn pool(
    hidden: &[f32],
    batch: usize,
    seq: usize,
    dim: usize,
    mask: &[u32],
    pooling: Pooling,
) -> Vec<Vec<f32>> {
    (0..batch)
        .map(|b| {
            let mut v = vec![0f32; dim];
            match pooling {
                Pooling::Cls => v.copy_from_slice(&hidden[b * seq * dim..b * seq * dim + dim]),
                Pooling::Mean => {
                    let mut count = 0f32;
                    for s in 0..seq {
                        let m = mask[b * seq + s] as f32;
                        count += m;
                        let t = &hidden[(b * seq + s) * dim..(b * seq + s + 1) * dim];
                        for (o, &x) in v.iter_mut().zip(t) {
                            *o += m * x;
                        }
                    }
                    let count = if count == 0.0 { 1.0 } else { count };
                    for o in &mut v {
                        *o /= count;
                    }
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            for o in &mut v {
                *o /= norm + 1e-12;
            }
            v
        })
        .collect()
}

/// The tokenizer exactly as fastembed configures it: truncation at
/// `min(max_tokens, model_max_length)`, padding to the longest text with the
/// model's pad token, and the special tokens of `special_tokens_map.json`.
pub fn load_tokenizer(files: &ModelFiles<'_>, max_tokens: usize) -> Result<Tokenizer> {
    let read_json = |p: &Path| -> Result<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(p).with_context(|| format!("read {}", p.display()))?)
            .with_context(|| format!("parse {}", p.display()))
    };
    let config = read_json(files.config)?;
    let special = read_json(files.special_tokens_map)?;
    let tok_config = read_json(files.tokenizer_config)?;
    let mut tokenizer =
        Tokenizer::from_file(files.tokenizer).map_err(|e| anyhow!("load tokenizer: {e}"))?;

    let model_max = tok_config["model_max_length"]
        .as_f64()
        .context("tokenizer_config.json has no numeric model_max_length")?
        as f32;
    let max_length = max_tokens.min(model_max as usize);
    let pad_value = &tok_config["pad_token"];
    let pad_token: String = pad_value
        .as_str()
        .or_else(|| pad_value["content"].as_str())
        .context("tokenizer_config.json has no pad_token")?
        .into();
    let pad_id = config["pad_token_id"]
        .as_u64()
        .map(|id| id as u32)
        .or_else(|| tokenizer.token_to_id(&pad_token))
        .unwrap_or(0);
    tokenizer
        .with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_token,
            pad_id,
            ..Default::default()
        }))
        .with_truncation(Some(TruncationParams {
            max_length,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("tokenizer truncation: {e}"))?;
    if let serde_json::Value::Object(map) = special {
        for value in map.values() {
            if let Some(content) = value.as_str() {
                if tokenizer.get_added_vocabulary().is_special_token(content) {
                    continue;
                }
                tokenizer
                    .add_special_tokens([AddedToken {
                        content: content.into(),
                        special: true,
                        ..Default::default()
                    }])
                    .map_err(|e| anyhow!("add special token: {e}"))?;
            } else if let (
                Some(content),
                Some(single_word),
                Some(lstrip),
                Some(rstrip),
                Some(normalized),
            ) = (
                value["content"].as_str(),
                value["single_word"].as_bool(),
                value["lstrip"].as_bool(),
                value["rstrip"].as_bool(),
                value["normalized"].as_bool(),
            ) {
                tokenizer
                    .add_special_tokens([AddedToken {
                        content: content.into(),
                        special: true,
                        single_word,
                        lstrip,
                        rstrip,
                        normalized,
                    }])
                    .map_err(|e| anyhow!("add special token: {e}"))?;
            }
        }
    }
    Ok(tokenizer)
}
