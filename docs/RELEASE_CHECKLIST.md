# Release checklist

- [x] Preserve source snapshots in an immutable archive.
- [x] Recover the four previously missing core algorithm files by exact SHA-256 match.
- [x] Produce clean reading copies without nonessential Python comments.
- [x] Verify cleaned Python abstract syntax trees against original code.
- [x] Reproduce statistical tables against archived results.
- [ ] Verify the retained PPO checkpoint and three HBS-derived partitions locally using the read-only checker.
- [ ] Recover historical flight README (not needed for numerical checks) and complete upstream dependency inventory.
- [ ] Review upstream licenses, dataset redistribution conditions and author license for original code.
- [ ] Create a fresh private GitHub repository and commit under the author's own GitHub-linked identity.
- [ ] Validate a clean-machine installation and end-to-end experiment smoke tests using authorized local inputs before claiming standalone reproduction.

This package does not contain a manuscript submission, credentials, or publicly released checkpoint. No new navigation experiments or PPO training were performed.
