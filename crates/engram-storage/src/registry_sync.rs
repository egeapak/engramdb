//! Registry facts between replicas (server plan §7.6).
//!
//! The parts of `registry.json` that mean the same on every machine travel
//! as `registry` record ops in the **global** store's op log, so they
//! replicate whenever `[sync] global` does:
//!
//! | Key | Fields | Meaning |
//! |---|---|---|
//! | `group:<group id>` | `name` | the group exists, under this name |
//! | `sub:<project id>:<group id>` | `on: true` | the project is subscribed; a removal unsubscribes |
//! | `label:<project id>` | `name` | the directory name of a checkout of the project |
//!
//! Paths and parent links stay local (machine topology). An origin URL needs
//! no fact: a project's id is the hash of its normalized origin, so a URL
//! names its project on any machine.
//!
//! - **Production.** `groups subscribe` / `unsubscribe` record their change
//!   ([`record_subscription`]). Before each sync cycle [`export_missing`]
//!   records every local group, subscription and label the fold has no
//!   record for at all (a fact from before sync was on), never a removal.
//! - **Import** ([`import`]) after each cycle and each server apply: the
//!   registry follows the fold. Groups are added, subscriptions of projects
//!   registered here are added or removed, labels are copied. A
//!   subscription of a project not registered here waits in the fold until
//!   it is. Declared: a local change made while sync was off loses to a
//!   fold record for the same key.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use engram_types::sync::OpBody;
use serde_json::{Map, Value};

use crate::error::Result;
use crate::paths;
use crate::registry::{GroupEntry, Registry, RegistryBackend};

/// The record kind of a registry fact.
pub const REGISTRY_RECORD: &str = "registry";

/// The registry facts a fold holds.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Facts {
    /// Group id → name.
    pub groups: BTreeMap<String, String>,
    /// (project id, group id) → subscribed. A key with no fact is absent.
    pub subscriptions: BTreeMap<(String, String), bool>,
    /// Project id → label.
    pub labels: BTreeMap<String, String>,
    /// Project id → the project it is an alias of (§5.3). No chains: an
    /// alias whose target is itself aliased, or that another alias
    /// targets, is left out.
    pub aliases: BTreeMap<String, String>,
}

fn group_key(gid: &str) -> String {
    format!("group:{gid}")
}
fn sub_key(pid: &str, gid: &str) -> String {
    format!("sub:{pid}:{gid}")
}
fn label_key(pid: &str) -> String {
    format!("label:{pid}")
}
/// One record per (from, to) pair, so two devices that alias one project to
/// two targets keep both records and the fold can pick the first.
fn alias_key(from: &str, to: &str) -> String {
    format!("alias:{from}:{to}")
}

fn named(name: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("name".into(), Value::String(name.into()));
    m
}

fn set(key: String, fields: Map<String, Value>) -> OpBody {
    OpBody::Record {
        ns: REGISTRY_RECORD.into(),
        key,
        at: crate::harvest_state::next_hlc(),
        fields,
        remove: false,
    }
}

fn subscription(pid: &str, gid: &str, on: bool) -> OpBody {
    if on {
        let mut m = Map::new();
        m.insert("on".into(), Value::Bool(true));
        set(sub_key(pid, gid), m)
    } else {
        OpBody::Record {
            ns: REGISTRY_RECORD.into(),
            key: sub_key(pid, gid),
            at: crate::harvest_state::next_hlc(),
            fields: Map::new(),
            remove: true,
        }
    }
}

fn append(bodies: Vec<OpBody>) {
    crate::transcript_sync::append_record(
        paths::GLOBAL_PROJECT_ID,
        bodies,
        "registry facts",
        |_| true,
    );
}

/// Record that `project_id` subscribed to (or unsubscribed from) the group
/// `name`. Best-effort, like every record.
pub async fn record_subscription(project_id: &str, name: &str, subscribed: bool) {
    let gid = paths::compute_group_id(name);
    let mut bodies = vec![subscription(project_id, &gid, subscribed)];
    if subscribed {
        bodies.insert(0, set(group_key(&gid), named(name)));
    }
    if let Err(e) = tokio::task::spawn_blocking(move || append(bodies)).await {
        tracing::warn!("registry facts: not recorded ({e})");
    }
}

/// The registry facts in the global store's fold; `None` when sync is off
/// for the global store.
pub fn facts() -> Result<Option<Facts>> {
    let global = crate::config::load_global_config_or_default_sync();
    let Some(sync) = crate::store::sync::open_for(paths::GLOBAL_PROJECT_ID, &global)? else {
        return Ok(None);
    };
    sync.with_fold(|c| {
        Ok(Some(
            c.state()
                .records
                .get(REGISTRY_RECORD)
                .map(facts_of)
                .unwrap_or_default(),
        ))
    })
}

fn facts_of(records: &BTreeMap<String, crate::oplog::RecordState>) -> Facts {
    let mut f = Facts::default();
    let mut alias_records = Vec::new();
    for (key, r) in records {
        let name = r
            .fields
            .get("name")
            .and_then(|v| v.val.as_str())
            .map(str::to_string);
        if let Some(gid) = key.strip_prefix("group:") {
            // A group id is derived from its name: a fact whose name does
            // not give its id is not one this binary wrote.
            if let Some(name) = name.filter(|n| paths::compute_group_id(n) == gid) {
                f.groups.insert(gid.to_string(), name);
            }
        } else if let Some(rest) = key.strip_prefix("sub:") {
            let Some((pid, gid)) = rest.split_once(':') else {
                continue;
            };
            // Ids from another device's data name directories (a group
            // store is opened from its id): only canonical ones count.
            if !crate::project_id::is_canonical_project_id(pid)
                || !paths::is_canonical_group_id(gid)
            {
                continue;
            }
            let on = r
                .fields
                .get("on")
                .and_then(|v| v.val.as_bool())
                .unwrap_or(false);
            f.subscriptions
                .insert((pid.to_string(), gid.to_string()), on);
        } else if let Some(pid) = key.strip_prefix("label:") {
            if !crate::project_id::is_canonical_project_id(pid) {
                continue;
            }
            if let Some(name) = name.filter(|n| valid_label(n) && n != pid) {
                f.labels.insert(pid.to_string(), name);
            }
        } else if let Some(rest) = key.strip_prefix("alias:") {
            let Some((from, to)) = rest.split_once(':') else {
                continue;
            };
            let on = r.fields.get("on").filter(|v| v.val.as_bool() == Some(true));
            if let Some(on) = on.filter(|_| {
                crate::project_id::is_canonical_project_id(from)
                    && crate::project_id::is_canonical_project_id(to)
                    && to != from
            }) {
                alias_records.push((on.at, from.to_string(), to.to_string()));
            }
        }
    }
    f.aliases = first_aliases(alias_records);
    f
}

/// The aliases that hold, from every alias record `(at, from, to)`: taken
/// in the order they were recorded, each is kept unless its source is
/// already an alias or a target, or its target is already an alias. So a
/// kept alias stays kept when later records arrive (no chain, no cycle, no
/// move), and every device picks the same set whatever order the records
/// arrived in. Only a record stamped earlier that arrives later can
/// displace one (declared).
pub fn first_aliases(
    mut records: Vec<(engram_types::sync::Hlc, String, String)>,
) -> BTreeMap<String, String> {
    records.sort();
    let mut aliases = BTreeMap::new();
    let mut targets = BTreeSet::new();
    for (_, from, to) in records {
        if aliases.contains_key(&from) || targets.contains(&from) || aliases.contains_key(&to) {
            continue;
        }
        targets.insert(to.clone());
        aliases.insert(from, to);
    }
    aliases
}

/// Why `from` cannot become an alias of `to` given the fold's `facts`, or
/// `None` when it can.
pub fn alias_refusal(facts: &Facts, from: &str, to: &str) -> Option<String> {
    if !crate::project_id::is_canonical_project_id(from)
        || !crate::project_id::is_canonical_project_id(to)
    {
        return Some("both must be project ids (16 lowercase hex characters)".into());
    }
    if from == to {
        return Some("a project cannot be an alias of itself".into());
    }
    if let Some(t) = facts.aliases.get(from) {
        return Some(format!("{from} is already an alias of {t}"));
    }
    if let Some(t) = facts.aliases.get(to) {
        return Some(format!(
            "{to} is itself an alias of {t}; name {t} instead (aliases do not chain)"
        ));
    }
    if facts.aliases.values().any(|t| t == from) {
        return Some(format!(
            "other projects are aliases of {from}; it cannot become an alias itself"
        ));
    }
    None
}

/// Record that `from` is an alias of `to` (`projects alias`). Errors when
/// the rules refuse it or the global store does not replicate (an alias
/// means nothing without a server).
pub async fn record_alias(from: &str, to: &str) -> Result<()> {
    let (from, to) = (from.to_string(), to.to_string());
    tokio::task::spawn_blocking(move || {
        let Some(facts) = facts()? else {
            return Err(crate::error::StorageError::Validation(
                "sync is off for the global store, where aliases are kept; attach a remote \
                 first (`engramdb remote attach <url>`)"
                    .into(),
            ));
        };
        if let Some(why) = alias_refusal(&facts, &from, &to) {
            return Err(crate::error::StorageError::Validation(why));
        }
        let mut m = Map::new();
        m.insert("on".into(), Value::Bool(true));
        append(vec![set(alias_key(&from, &to), m)]);
        // `append` only warns when the log refuses the op; an alias the
        // user asked for must not be reported as made when it was not.
        match self::facts()? {
            Some(f) if f.aliases.get(&from) == Some(&to) => Ok(()),
            _ => Err(crate::error::StorageError::Validation(
                "the alias was not recorded in the global store's op log (see the warning above)"
                    .into(),
            )),
        }
    })
    .await
    .map_err(|e| crate::error::StorageError::Validation(format!("registry facts: {e}")))?
}

/// A label is a directory name: one line, no separator, bounded.
fn valid_label(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.contains(['/', '\\'])
        && !name.chars().any(char::is_control)
}

/// The facts of `registry` that `facts` has no record for, as record ops
/// (never a removal).
fn missing(
    registry: &Registry,
    facts: &Facts,
    hosted: Option<&Path>,
    syncs: impl Fn(&str) -> bool,
) -> Vec<OpBody> {
    let mut out = Vec::new();
    for g in &registry.groups {
        if !facts.groups.contains_key(&g.group_id) && paths::compute_group_id(&g.name) == g.group_id
        {
            out.push(set(group_key(&g.group_id), named(&g.name)));
        }
    }
    for e in &registry.projects {
        // A project that does not replicate sends nothing about itself.
        if !crate::project_id::is_canonical_project_id(&e.project_id) || !syncs(&e.project_id) {
            continue;
        }
        for gid in &e.subscriptions {
            if !paths::is_canonical_group_id(gid) {
                continue;
            }
            if !facts
                .subscriptions
                .contains_key(&(e.project_id.clone(), gid.clone()))
            {
                out.push(subscription(&e.project_id, gid, true));
            }
        }
        if e.parent_project_id.is_some() || facts.labels.contains_key(&e.project_id) {
            continue;
        }
        let path = Path::new(&e.project_path);
        if hosted.is_some_and(|h| path.starts_with(h)) {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if valid_label(name) && name != e.project_id {
                out.push(set(label_key(&e.project_id), named(name)));
            }
        }
    }
    out
}

/// Record every local group, subscription and project label the global
/// fold has no record for. The count recorded.
pub async fn export_missing(registry: &dyn RegistryBackend) -> Result<usize> {
    let reg = registry.load().await?;
    tokio::task::spawn_blocking(move || {
        let Some(facts) = facts()? else {
            return Ok(0);
        };
        let hosted = paths::hosted_dir()
            .ok()
            .map(|h| h.canonicalize().unwrap_or(h));
        let global = crate::config::load_global_config_or_default_sync();
        let bodies = missing(&reg, &facts, hosted.as_deref(), |pid| {
            crate::store::sync::sync_options(pid, &global).is_some()
        });
        let n = bodies.len();
        append(bodies);
        Ok(n)
    })
    .await
    .map_err(|e| crate::error::StorageError::Validation(format!("registry facts: {e}")))?
}

/// Apply `facts` to `reg`; whether anything changed.
fn apply(reg: &mut Registry, facts: &Facts) -> bool {
    let mut changed = false;
    let known: BTreeSet<String> = reg.groups.iter().map(|g| g.group_id.clone()).collect();
    for (gid, name) in &facts.groups {
        if !known.contains(gid) {
            reg.groups.push(GroupEntry {
                group_id: gid.clone(),
                name: name.clone(),
            });
            changed = true;
        }
    }
    for e in &mut reg.projects {
        for ((pid, gid), on) in facts
            .subscriptions
            .range((e.project_id.clone(), String::new())..)
        {
            if pid != &e.project_id {
                break;
            }
            let has = e.subscriptions.contains(gid);
            if *on && !has {
                e.subscriptions.push(gid.clone());
                changed = true;
            } else if !*on && has {
                e.subscriptions.retain(|g| g != gid);
                changed = true;
            }
        }
    }
    for (pid, name) in &facts.labels {
        if reg.labels.get(pid) != Some(name) {
            reg.labels.insert(pid.clone(), name.clone());
            changed = true;
        }
    }
    if reg.aliases != facts.aliases {
        reg.aliases = facts.aliases.clone();
        changed = true;
    }
    changed
}

/// Bring `registry` to the global fold's facts. Whether it changed.
pub async fn import(registry: &dyn RegistryBackend) -> Result<bool> {
    let Some(facts) = tokio::task::spawn_blocking(facts)
        .await
        .map_err(|e| crate::error::StorageError::Validation(format!("registry facts: {e}")))??
    else {
        return Ok(false);
    };
    // Read without the lock first: most imports change nothing.
    let mut reg = registry.load().await?;
    if !apply(&mut reg, &facts) {
        return Ok(false);
    }
    // Declared: the facts were read before the lock, so a subscription
    // recorded in between can be undone here until the next import.
    let _lock = registry.lock_exclusive().await?;
    let mut reg = registry.load().await?;
    if !apply(&mut reg, &facts) {
        return Ok(false);
    }
    registry.save(&reg).await?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::RegistryEntry;

    fn fold(bodies: &[OpBody]) -> Facts {
        let mut records: BTreeMap<String, crate::oplog::RecordState> = BTreeMap::new();
        for b in bodies {
            if let OpBody::Record {
                key,
                at,
                fields,
                remove,
                ..
            } = b
            {
                records
                    .entry(key.clone())
                    .or_default()
                    .apply(*at, fields, *remove);
            }
        }
        facts_of(&records)
    }

    fn entry(pid: &str, path: &str, subs: &[&str]) -> RegistryEntry {
        RegistryEntry {
            project_id: pid.into(),
            project_path: path.into(),
            parent_project_id: None,
            subscriptions: subs.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn a_subscription_round_trips_and_an_unsubscribe_removes_it() {
        let gid = paths::compute_group_id("team");
        let mut ops = vec![set(group_key(&gid), named("team"))];
        ops.push(subscription("00000000000000a1", &gid, true));
        let facts = fold(&ops);
        assert_eq!(facts.groups.get(&gid).map(String::as_str), Some("team"));

        let mut reg = Registry::default();
        reg.projects.push(entry("00000000000000a1", "/a/repo", &[]));
        assert!(apply(&mut reg, &facts));
        assert_eq!(reg.projects[0].subscriptions, vec![gid.clone()]);
        assert_eq!(reg.groups.len(), 1);
        assert!(!apply(&mut reg, &facts), "a second import changes nothing");

        ops.push(subscription("00000000000000a1", &gid, false));
        assert!(apply(&mut reg, &fold(&ops)));
        assert!(reg.projects[0].subscriptions.is_empty());
        // A later subscribe wins over the removal.
        ops.push(subscription("00000000000000a1", &gid, true));
        assert!(apply(&mut reg, &fold(&ops)));
        assert_eq!(reg.projects[0].subscriptions, vec![gid]);
    }

    #[test]
    fn a_fact_for_an_unregistered_project_waits_and_a_forged_group_is_ignored() {
        let gid = paths::compute_group_id("team");
        let facts = fold(&[
            subscription("00000000000000e1", &gid, true),
            set(group_key("__g_not_derived"), named("team")),
        ]);
        let mut reg = Registry::default();
        reg.projects.push(entry("00000000000000a1", "/a/repo", &[]));
        assert!(!apply(&mut reg, &facts));
        assert!(reg.groups.is_empty());
    }

    #[test]
    fn export_records_only_what_the_fold_lacks_and_never_a_hosted_label() {
        let gid = paths::compute_group_id("team");
        let mut reg = Registry::default();
        reg.groups.push(GroupEntry {
            group_id: gid.clone(),
            name: "team".into(),
        });
        reg.projects
            .push(entry("00000000000000a1", "/a/repo", &[&gid]));
        reg.projects.push(entry(
            "00000000000000a2",
            "/data/hosted/00000000000000a2",
            &[],
        ));
        let hosted = Path::new("/data/hosted");
        let out = missing(&reg, &Facts::default(), Some(hosted), |_| true);
        let keys: Vec<String> = out
            .iter()
            .filter_map(|b| match b {
                OpBody::Record { key, .. } => Some(key.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            keys,
            vec![
                group_key(&gid),
                sub_key("00000000000000a1", &gid),
                label_key("00000000000000a1")
            ]
        );
        // A removal recorded elsewhere is not undone by the export.
        let facts = fold(&[
            set(group_key(&gid), named("team")),
            subscription("00000000000000a1", &gid, false),
            set(label_key("00000000000000a1"), named("repo")),
        ]);
        assert!(missing(&reg, &facts, Some(hosted), |_| true).is_empty());
        assert_eq!(
            facts.labels.get("00000000000000a1").map(String::as_str),
            Some("repo")
        );
    }

    #[test]
    fn a_forged_subscription_id_and_an_opted_out_project_are_ignored() {
        let facts = fold(&[
            subscription("00000000000000a1", "__g_/../../x", true),
            subscription("../p", &paths::compute_group_id("team"), true),
            set(label_key("00000000000000a1"), named("00000000000000a1")),
        ]);
        assert!(facts.subscriptions.is_empty() && facts.labels.is_empty());
        let gid = paths::compute_group_id("team");
        let mut reg = Registry::default();
        reg.projects
            .push(entry("00000000000000a1", "/a/repo", &[&gid]));
        assert!(missing(&reg, &Facts::default(), None, |_| false).is_empty());
    }

    #[test]
    fn a_label_must_be_a_directory_name() {
        let facts = fold(&[
            set(label_key("00000000000000a1"), named("../etc")),
            set(label_key("00000000000000a2"), named("ok-name")),
        ]);
        assert_eq!(facts.labels.len(), 1);
        assert!(facts.labels.contains_key("00000000000000a2"));
    }

    fn alias(from: &str, to: &str) -> OpBody {
        let mut m = Map::new();
        m.insert("on".into(), Value::Bool(true));
        set(alias_key(from, to), m)
    }

    #[test]
    fn the_first_alias_holds_and_later_conflicts_are_ignored() {
        let (a, b, c) = ("00000000000000a1", "00000000000000a2", "00000000000000a3");
        let facts = fold(&[alias(a, b)]);
        assert_eq!(facts.aliases.get(a).map(String::as_str), Some(b));
        // Each list is in recording order; every arrival order folds the
        // same (`fold` applies records by key, so the order here is the
        // stamps' order, not the arrival order).
        let expect = |ops: &[OpBody], want: &[(&str, &str)]| {
            let want: BTreeMap<String, String> = want
                .iter()
                .map(|(f, t)| (f.to_string(), t.to_string()))
                .collect();
            let mut rev = ops.to_vec();
            rev.reverse();
            assert_eq!(fold(ops).aliases, want);
            // Reversed arrival, same stamps: same answer.
            assert_eq!(fold(&rev).aliases, want);
        };
        // A later chain link, a later move and a later cycle are ignored.
        expect(&[alias(a, b), alias(b, c)], &[(a, b)]);
        expect(&[alias(a, b), alias(a, c)], &[(a, b)]);
        expect(&[alias(a, b), alias(b, a)], &[(a, b)]);
        expect(&[alias(a, b), alias(c, a)], &[(a, b)]);
        // Two aliases of one target are fine.
        expect(&[alias(a, b), alias(c, b)], &[(a, b), (c, b)]);
        // Self aliases and ids that are not project ids never count.
        assert!(fold(&[alias(a, a)]).aliases.is_empty());
        assert!(fold(&[alias("../../etc", b)]).aliases.is_empty());
        assert!(fold(&[alias(a, "global")]).aliases.is_empty());
    }

    #[test]
    fn alias_refusal_names_the_rule() {
        let (a, b, c) = ("00000000000000a1", "00000000000000a2", "00000000000000a3");
        let facts = fold(&[alias(a, b)]);
        assert!(alias_refusal(&facts, c, c).unwrap().contains("itself"));
        assert!(alias_refusal(&facts, "global", b)
            .unwrap()
            .contains("project ids"));
        assert!(alias_refusal(&facts, a, c)
            .unwrap()
            .contains("already an alias"));
        assert!(alias_refusal(&facts, c, a)
            .unwrap()
            .contains("do not chain"));
        assert!(alias_refusal(&facts, b, c)
            .unwrap()
            .contains("other projects"));
        assert_eq!(alias_refusal(&facts, c, b), None);
    }
}
