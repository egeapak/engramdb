#!/usr/bin/env python3
"""Decide whether a release may move the names that mean "the newest one".

GitHub's "Latest" release, the image tag `latest` and the image tag
`<major>.<minor>` follow whatever was published last unless the workflow says
otherwise. With two releases close together (v0.11.0's build takes longer than
v0.12.0's), or with a later patch of an old version, the older version would
take them over.

Usage:
    gh api --paginate repos/<owner>/<repo>/releases \
        --jq '.[] | select((.draft or .prerelease) | not) | .tag_name' |
        release_channels.py v0.11.1
    release_channels.py --self-test

Reads the tags of the published stable releases, one per line, and prints

    latest=true|false   no higher stable version is published
    minor=true|false    no higher stable version of the same <major>.<minor> is

in the form `$GITHUB_OUTPUT` takes. A pre-release (v1.0.0-rc.1) moves neither.
"""

import re
import sys

STABLE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


def parse(tag):
    m = STABLE.fullmatch(tag.strip())
    return tuple(int(n) for n in m.groups()) if m else None


def channels(tag, published):
    own = parse(tag)
    if own is None:
        return {"latest": False, "minor": False}
    others = [v for v in map(parse, published) if v is not None]
    return {
        "latest": all(v <= own for v in others),
        "minor": all(v <= own for v in others if v[:2] == own[:2]),
    }


def self_test():
    cases = [
        # tag, published, latest, minor
        ("v0.11.0", ["v0.10.0", "v0.9.0"], True, True),
        ("v0.12.0", ["v0.11.0", "v0.10.0"], True, True),
        # v0.12.0 was published while v0.11.0 was still building.
        ("v0.11.0", ["v0.12.0", "v0.10.0"], False, True),
        # A patch of an old version, and a second run of an old tag.
        ("v0.11.1", ["v0.12.0", "v0.11.0"], False, True),
        ("v0.11.0", ["v0.11.1", "v0.11.0"], False, False),
        # Versions are numbers, not text, and the own release may be listed.
        ("v0.10.0", ["v0.9.0", "v0.10.0"], True, True),
        ("v0.9.1", ["v0.10.0", "v0.9.0"], False, True),
        ("v1.0.0-rc.1", ["v0.12.0"], False, False),
        ("v0.1.0", [], True, True),
        ("v0.12.0", ["v1.0.0-rc.1", "nightly", ""], True, True),
    ]
    for tag, published, latest, minor in cases:
        got = channels(tag, published)
        want = {"latest": latest, "minor": minor}
        if got != want:
            sys.exit(f"self-test: {tag} beside {published}: got {got}, want {want}")
    print(f"self-test: {len(cases)} cases passed")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--self-test":
        return self_test()
    for name, value in channels(sys.argv[1], sys.stdin).items():
        print(f"{name}={str(value).lower()}")


if __name__ == "__main__":
    main()
