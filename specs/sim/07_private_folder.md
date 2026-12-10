# Part 7: private folder (reports, lecture material)

Goal: `gnss-aj-sim` becomes public in February 2027; reports and lecture material never become public.
Git cannot hide one folder of a public repo, so `private/` is a separate PRIVATE repo mounted as a submodule.
Public viewers see only a link they cannot open. Nothing private ever enters the public repo's history.

## Steps
1. Create the private repo and its layout:
   ```bash
   mkdir ../gnss-aj-private && cd ../gnss-aj-private && git init
   mkdir -p report presentation notes
   ```
   - `README.md`: what lives here; link to the shared Drive folder for videos.
   - `.gitignore`: `*.mp4 *.mov *.mkv *.zip *.aux *.log *.synctex.gz` (videos go to Drive, not git:
     GitHub rejects files > 100 MB and the lecture recording is not ours to publish).
   ```bash
   git add -A && git commit -m "init private"
   gh repo create gnss-aj-private --private --source=. --remote=origin --push
   cd ../gnss-aj-sim
   ```
2. Mount it in the public repo:
   ```bash
   git submodule add https://github.com/leonshumil/gnss-aj-private.git private
   git commit -m "add private submodule" && git push
   ```
3. Add to README (public): "`private/` is a private submodule (course material); clone without it works."
4. Before the flip, confirm nothing private is in history:
   `git log --all --stat | grep -iE "\.mp4|report|\.pdf"` should print nothing outside `private`.

## Daily use
- Clone with private: `git clone --recurse-submodules ...`. Alon needs access to BOTH repos.
- Edit inside `private/`: commit and push there first, then in the main repo `git add private && git commit`
  (the main repo stores only the pointer).

## February 2027
```bash
gh repo edit leonshumil/gnss-aj-sim --visibility public --accept-visibility-change-consequences
```
`gnss-aj-private` stays private.
