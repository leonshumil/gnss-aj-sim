# Part 5: demo, README, push to GitHub

Read `00_context.md` first. Parts 1-4 exist and `pytest` is green.

## Build
1. `run_demo.py` (default scenario), saves to `figs/`:
   - `spectrum.png`: singular values of X (log y), with XJ alone and XW alone overlaid; mark r_true.
   - `correlation.png`: corr vs code phase, 3 panels: no jammer / jammer on / jammer on + project(X, U_true).
   - prints the check-6 table. Must run in < 10 s.
2. `requirements.txt`: numpy, scipy, matplotlib, pytest.
3. `README.md` (short):
   - install `pip install -r requirements.txt`, `pytest -q`, `python run_demo.py`.
   - the frozen interface block and the X indexing rule (copy from context), default scenario table.
   - new scenario example:
     ```python
     cfg = default_config(); cfg.jammers[0].angle_deg = 45; out = simulate(cfg)
     ```
   - what is NOT here: estimating U (SVD, rSVD, Lanczos, ACA) is the analysis stage.
4. Clean up: type hints, docstrings, no dead code, `pytest -q` green. Copy the `specs/` folder into the repo.

## Push
```bash
git add -A && git commit -m "part 5: demo and README"
gh repo create gnss-aj-sim --private --source=. --remote=origin --push
git tag v0.1 && git push origin v0.1
```
(Leon adds Alon as collaborator: repo Settings > Collaborators.)

## Done when
- `pytest -q` passes all checks 1-6.
- `python run_demo.py` produces both figures in < 10 s.
- Someone who has not seen the code can change a jammer angle and rerun from the README alone.
- Repo `gnss-aj-sim` on GitHub with tag `v0.1`.
