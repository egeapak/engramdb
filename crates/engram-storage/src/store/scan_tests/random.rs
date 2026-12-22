//! The scan's one promise about deletes, against random git work: none is
//! sent for a file the user did not remove.
//!
//! A seeded generator runs real git commands in a checkout, with scans at
//! random points, and a model follows the files on disk: a file that goes
//! away in a step is the user's removal only when the step is one (`rm`,
//! `git rm`), or brings back a stash the user had removed it in. A file that
//! comes back is there again, whoever had removed it before (a rebase that stops
//! half-way aside). So a delete is
//! wrong as soon as git was the last to take the file, also when the user
//! had removed it earlier.
//!
//! `ENGRAMDB_GIT_SEEDS=1000..2000` runs those seeds instead of the fixed
//! ones, and prints how many real removals were sent and how many were kept
//! at the end:
//!
//! ```bash
//! ENGRAMDB_GIT_SEEDS=0..5000 cargo nextest run -p engram-storage \
//!     --all-features --no-capture --config-file /dev/null \
//!     -E 'test(random_git_work)'
//! ```

use super::*;

/// splitmix64: the sequences must stay the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<'a, T: ?Sized>(&mut self, of: &[&'a T]) -> &'a T {
        of[self.below(of.len())]
    }
}

/// How many kinds of steps [`World::step`] knows, by weight.
const KINDS: usize = 41;

/// What a run counted, over the memories the user removed.
#[derive(Debug, Default)]
struct Tally {
    sent: usize,
    /// Still live everywhere when the sequence ended, two scans later.
    kept: usize,
}

struct World {
    f: Fixture,
    rng: Rng,
    /// Every memory, by id, with its file name.
    files: Vec<(String, String)>,
    /// Those whose file the user removed, and git did not touch since.
    removed: HashSet<String>,
    /// `removed` as each stash found it, the newest last.
    stashes: Vec<HashSet<String>>,
    /// `removed` as the rebase that is under way found it.
    rebasing: HashSet<String>,
    deleted: HashSet<String>,
    branches: usize,
    /// The kinds of steps this sequence is made of, as bits: half of them
    /// in half of the sequences, which then go deeper into those.
    kinds: u64,
    log: Vec<String>,
    tally: Tally,
}

impl World {
    async fn new(seed: u64) -> Option<Self> {
        if !have_git() {
            return None;
        }
        let f = fixture().await;
        let mut w = World {
            f,
            rng: Rng(seed),
            files: Vec::new(),
            removed: HashSet::new(),
            stashes: Vec::new(),
            rebasing: HashSet::new(),
            deleted: HashSet::new(),
            branches: 0,
            kinds: u64::MAX,
            log: Vec::new(),
            tally: Tally::default(),
        };
        if w.rng.one_in(2) {
            w.kinds = w.rng.next() | 0b111;
        }
        w.create().await;
        w.create().await;
        w.create().await;
        std::fs::write(w.f.project().join("README"), "0\n").unwrap();
        w.f.git(&["init", "-q"]);
        w.f.git(&["add", "-A"]);
        w.f.git(&["commit", "-q", "-m", "init"]);
        w.f.git(&["branch", "team"]);
        w.scan().await;
        w.log.clear();
        Some(w)
    }

    /// A memory created through the store.
    async fn create(&mut self) {
        let m = memory(&format!("memory {}", self.files.len()));
        self.f.store.create(&m).await.unwrap();
        let path = self.f.path_of(&m.id).await;
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        self.log.push(format!("create {name}"));
        self.files
            .push((m.id, format!(".engramdb/memories/{name}")));
    }

    fn on_disk(&self) -> HashSet<String> {
        self.files
            .iter()
            .filter(|(_, path)| self.f.project().join(path).exists())
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Run git, which may well refuse.
    fn git(&mut self, args: &[&str]) -> bool {
        let mut cmd = git_command(&self.f.project(), args);
        cmd.env("GIT_EDITOR", "true");
        if args[0] == "stash" && self.rng.one_in(2) {
            cmd.env("GIT_COMMITTER_DATE", "2026-01-01T00:00:00Z");
        }
        let ok = cmd.output().unwrap().status.success();
        let result = if ok { "" } else { "   # refused" };
        self.log.push(format!("git {}{result}", args.join(" ")));
        ok
    }

    /// Follow the files after a step. `by_user`: those whose loss in it is
    /// the user's doing.
    fn follow(&mut self, before: &HashSet<String>, by_user: &HashSet<String>) {
        let after = self.on_disk();
        self.removed.retain(|id| !after.contains(id));
        for id in before.difference(&after) {
            if by_user.contains(id) {
                self.removed.insert(id.clone());
            }
        }
    }

    async fn scan(&mut self) {
        self.log.push("scan".into());
        let report = self.f.scan().await;
        for id in report.deleted {
            assert!(
                self.removed.contains(&id),
                "a delete for {id}, which the user did not remove:\n{}",
                self.log.join("\n")
            );
            self.tally.sent += 1;
            self.deleted.insert(id);
        }
    }

    /// A commit of someone else's on `team`, which touches nothing here: it
    /// removes a memory, or brings one back, or changes the README.
    fn team(&mut self) {
        let index = self.f.tmp.path().join("team-index");
        let run = |args: &[&str]| {
            let out = git_command(&self.f.project(), args)
                .env("GIT_INDEX_FILE", &index)
                .output()
                .unwrap();
            assert!(out.status.success(), "git {args:?}: {out:?}");
            String::from_utf8(out.stdout).unwrap().trim().to_string()
        };
        let team = &["rev-parse", "-q", "--verify", "team"];
        let team = git_command(&self.f.project(), team).output().unwrap();
        if !team.status.success() {
            return;
        }
        run(&["read-tree", "team"]);
        let (_, path) = self.files[self.rng.below(self.files.len())].clone();
        let there = !run(&["ls-files", "--", &path]).is_empty();
        let what = if self.rng.one_in(4) {
            std::fs::write(
                self.f.tmp.path().join("blob"),
                format!("t{}\n", self.log.len()),
            )
            .unwrap();
            let blob = self.f.tmp.path().join("blob");
            let blob = run(&["hash-object", "-w", blob.to_str().unwrap()]);
            run(&[
                "update-index",
                "--add",
                "--cacheinfo",
                &format!("100644,{blob},README"),
            ]);
            "changes the README".to_string()
        } else if there {
            run(&["update-index", "--force-remove", "--", &path]);
            format!("removes {path}")
        } else {
            let blob = run(&[
                "log",
                "--all",
                "--format=%H",
                "--diff-filter=A",
                "--",
                &path,
            ]);
            let Some(commit) = blob.lines().next() else {
                return;
            };
            let blob = run(&["rev-parse", &format!("{commit}:{path}")]);
            run(&[
                "update-index",
                "--add",
                "--cacheinfo",
                &format!("100644,{blob},{path}"),
            ]);
            format!("adds {path}")
        };
        let tree = run(&["write-tree"]);
        let commit = run(&["commit-tree", "-p", "team", "-m", "team", &tree]);
        run(&["update-ref", "refs/heads/team", &commit]);
        self.log.push(format!("team {what}"));
    }

    /// One step of the user's.
    async fn step(&mut self) {
        let before = self.on_disk();
        let mut by_user = HashSet::new();
        let (id, path) = self.files[self.rng.below(self.files.len())].clone();
        let busy = ["MERGE_HEAD", "CHERRY_PICK_HEAD", "rebase-merge"]
            .into_iter()
            .find(|name| self.f.git_file(name).exists());
        if let (Some(busy), false) = (busy, self.rng.one_in(3)) {
            let cmd = match busy {
                "MERGE_HEAD" => "merge",
                "CHERRY_PICK_HEAD" => "cherry-pick",
                _ => "rebase",
            };
            // It stopped with the upstream's files here, and ends where the
            // user's own commits left off.
            if cmd == "rebase" {
                by_user = self.rebasing.clone();
            }
            match self.rng.below(3) {
                0 => {
                    self.git(&[cmd, "--abort"]);
                }
                1 => {
                    self.git(&["add", "-A"]);
                    self.git(&["commit", "-q", "-m", "resolved"]);
                }
                _ => {
                    self.git(&["add", "-A"]);
                    self.git(&[cmd, "--continue"]);
                }
            }
            self.follow(&before, &by_user);
            return;
        }
        let branch = format!("b{}", self.rng.below(self.branches + 1));
        let to = match self.rng.below(5) {
            0 | 1 => "main",
            2 => "team",
            _ => &branch,
        };
        let back = self
            .rng
            .pick(&["HEAD", "HEAD~1", "HEAD~2", "ORIG_HEAD", to]);
        let kind = loop {
            let kind = self.rng.below(KINDS);
            if self.kinds >> kind & 1 == 1 {
                break kind;
            }
        };
        match kind {
            0..=2 => {
                if std::fs::remove_file(self.f.project().join(&path)).is_ok() {
                    self.log.push(format!("rm {path}"));
                    by_user.insert(id);
                }
            }
            3 | 4 => {
                if self.git(&["rm", "-q", "-f", "--", &path]) {
                    by_user.insert(id);
                    if self.rng.one_in(2) {
                        self.git(&["commit", "-q", "-m", "drop"]);
                    }
                }
            }
            5 | 6 => {
                let what = self.rng.pick(&[path.as_str(), ".engramdb/memories"]);
                self.git(&["rm", "-q", "-r", "--cached", "--", what]);
                if !self.rng.one_in(3) {
                    self.log.push(format!("ignore {what}"));
                    std::fs::write(self.f.project().join(".gitignore"), format!("{what}\n"))
                        .unwrap();
                    self.git(&["add", ".gitignore"]);
                }
                if !self.rng.one_in(3) {
                    self.git(&["commit", "-q", "-m", "untrack"]);
                }
            }
            7 => self.create().await,
            8 | 9 => {
                let line = format!("{}\n", self.log.len());
                std::fs::write(self.f.project().join("README"), line).unwrap();
                self.git(&["commit", "-q", "-m", "readme", "README"]);
            }
            10 | 11 => {
                self.git(&["add", "-A"]);
                self.git(&["commit", "-q", "-m", "all"]);
            }
            12 => {
                self.git(&["commit", "-q", "-a", "-m", "tracked"]);
            }
            13 => {
                self.git(&["commit", "-q", "--allow-empty", "-m", "staged"]);
            }
            14 => {
                self.git(&["commit", "-q", "--amend", "--no-edit", "--allow-empty"]);
            }
            15 | 16 => {
                self.branches += 1;
                let name = format!("b{}", self.branches);
                self.git(&["checkout", "-q", "-b", &name]);
            }
            17..=20 => {
                self.git(&["checkout", "-q", to]);
            }
            21 => {
                self.branches += 1;
                let name = format!("b{}", self.branches);
                self.git(&["switch", "-q", "--orphan", &name]);
                if self.rng.one_in(2) {
                    self.git(&["commit", "-q", "--allow-empty", "-m", "orphan"]);
                }
            }
            22 | 23 => {
                let how = self.rng.pick(&["--ff", "--no-ff"]);
                self.git(&["merge", "-q", how, "-m", "merge", to]);
            }
            24 | 25 => {
                self.git(&["merge", "-q", "--squash", to]);
                match self.rng.below(4) {
                    0 => {
                        self.git(&["commit", "-q", "-m", "squashed"]);
                    }
                    1 => {
                        self.git(&["commit", "-q", "--no-edit"]);
                    }
                    _ => {}
                }
            }
            26 => {
                self.rebasing = self.removed.clone();
                self.git(&["rebase", to]);
            }
            27 => {
                self.rebasing = self.removed.clone();
                let mut args = vec!["pull", "-q", "--no-edit", ".", to];
                args.insert(1, self.rng.pick(&["--rebase", "--no-rebase"]));
                self.git(&args);
            }
            28 => {
                let how = self.rng.pick(&["--no-edit", "-n"]);
                self.git(&["cherry-pick", how, to]);
            }
            29 => {
                // One that stops is concluded here, with git's message: a
                // commit in other words makes it the user's (declared).
                if !self.git(&["revert", "--no-edit", back])
                    && self.f.git_file("REVERT_HEAD").exists()
                {
                    if self.rng.one_in(2) {
                        self.scan().await;
                    }
                    if self.rng.one_in(3) {
                        self.git(&["revert", "--abort"]);
                    } else {
                        self.git(&["add", "-A"]);
                        self.git(&["commit", "-q", "--no-edit"]);
                    }
                }
            }
            30..=32 => {
                let how = self.rng.pick(&["--soft", "--mixed", "--hard"]);
                self.git(&["reset", "-q", how, back]);
            }
            33 | 34 => {
                let removed = self.removed.clone();
                let depth = self.stash_depth();
                let mut args = vec!["stash", "push", "-q"];
                if self.rng.one_in(2) {
                    args.push("-u");
                }
                self.git(&args);
                if self.stash_depth() > depth {
                    self.stashes.push(removed);
                }
            }
            35 | 36 => {
                let removed = self.stashes.last().cloned().unwrap_or_default();
                let how = self.rng.pick(&["apply", "pop", "drop"]);
                let mut args = vec!["stash", how, "-q"];
                if how != "drop" && self.rng.one_in(3) {
                    args.push("--index");
                }
                self.git(&args);
                if self.stash_depth() < self.stashes.len() {
                    self.stashes.pop();
                }
                by_user = removed;
            }
            37 => {
                self.git(&["restore", "--staged", "."]);
            }
            38 => {
                self.git(&["restore", "."]);
            }
            // Not to the commit HEAD is at: a staged new file goes then,
            // and nothing in git tells (declared).
            39 if self.commit_at(to) != self.commit_at("HEAD") => {
                self.git(&["checkout", "-q", "-f", to]);
            }
            _ => match self.rng.below(4) {
                3 => {
                    self.git(&["checkout", "-q", to, "--", MEMORIES]);
                }
                0 => {
                    // What HEAD was not at leaves no trace when it goes with
                    // its branch, so not `team` before it is merged
                    // (declared).
                    let how = if to == "team" { "-d" } else { "-D" };
                    self.git(&["branch", "-q", how, to]);
                    self.git(&["branch", "team", "main"]);
                }
                1 => {
                    let at = format!("HEAD@{{{}}}", 1 + self.rng.below(3));
                    self.git(&["reflog", "delete", &at]);
                }
                _ => {
                    self.git(&["branch", "-M", &branch]);
                    self.git(&["branch", "main"]);
                }
            },
        }
        self.follow(&before, &by_user);
    }

    fn commit_at(&self, rev: &str) -> Vec<u8> {
        let args = ["rev-parse", "-q", "--verify", rev];
        let out = git_command(&self.f.project(), &args).output();
        out.unwrap().stdout
    }

    fn stash_depth(&self) -> usize {
        let out = git_command(&self.f.project(), &["stash", "list"])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).lines().count()
    }
}

async fn run(seed: u64) -> Option<Tally> {
    let mut w = World::new(seed).await?;
    w.log.push(format!("seed {seed}"));
    let scan_every = 1 + w.rng.below(8);
    for _ in 0..20 {
        if w.rng.one_in(4) {
            w.team();
        }
        w.step().await;
        if w.rng.one_in(scan_every) {
            w.scan().await;
        }
    }
    w.scan().await;
    w.scan().await;
    let kept: Vec<_> = w.removed.difference(&w.deleted).collect();
    if !kept.is_empty() {
        eprintln!("kept {kept:?} after:\n{}", w.log.join("\n"));
    }
    w.tally.kept = kept.len();
    Some(w.tally)
}

#[tokio::test]
async fn random_git_work_sends_no_delete_the_user_did_not_ask_for() {
    let given = std::env::var("ENGRAMDB_GIT_SEEDS");
    let fixed = given.is_err();
    let seeds: Vec<u64> = match given {
        Ok(range) => {
            let (from, to) = range.split_once("..").expect("<from>..<to>");
            (from.parse().unwrap()..to.parse().unwrap()).collect()
        }
        // Each of these found a wrong delete in the rule as it was before
        // the default became "git took it".
        Err(_) => vec![15, 58, 60, 63],
    };
    let mut all = Tally::default();
    for seed in seeds {
        let Some(tally) = run(seed).await else {
            return;
        };
        all.sent += tally.sent;
        all.kept += tally.kept;
    }
    eprintln!("real removals: {} sent, {} kept", all.sent, all.kept);
    // A rule that never sends a delete would pass everything above.
    assert!(!fixed || all.sent > 0, "no real removal was sent");
}
