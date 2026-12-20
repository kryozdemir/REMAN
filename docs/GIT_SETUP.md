# GitHub setup

Create a new private repository named REMAN under your own account. Use an empty repository if possible. The first commit should be made from your own authenticated Git client using your verified GitHub-linked email.

From the extracted staging directory:

```bash
git init -b main
git config --local user.name "Koray Özdemir"
git config --local user.email "YOUR_GITHUB_VERIFIED_EMAIL"
git add .
git status --short
git diff --cached --stat
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
git commit -m "Initial REMAN research repository"
git remote add origin https://github.com/kryozdemir/REMAN.git
git push -u origin main
```

Replace the email placeholder before committing. No automatic commit is made in this package. Use the GitHub account's own noreply address if preferred. If the remote already has an initial README commit, clone it first and copy the package contents into the clone instead of overwriting its history. Do not force-push. The repository is still private pending release and attribution review. Git contribution history is distinct from scientific attribution and upstream copyright notices, which must remain intact.
