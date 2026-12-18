# PAMAP2: activity recognition for unseen users

This project follows Obinna Lawrence Unah's submitted colloquium (4 December 2026). It compares L2-softmax (S1), Euclidean majority kNN (S2), and class-balanced inverse-distance kNN (S3) with identical nested leave-one-subject-out (LOSO) data. No raw dataset is included.

## Run MATLAB (preferred for the course)

1. Download PAMAP2 from https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring (DOI 10.24432/C5NW2H). Unzip the outer and inner ZIPs. Find the `PAMAP2_Dataset/Protocol` folder containing `subject101.dat` through `subject109.dat`.
2. Extract this project ZIP and set MATLAB Current Folder to the extracted project directory (where `run_task.m` is). MATLAB R2022b or newer is recommended (no extra toolboxes). Run:

   ```matlab
   report = run_task('C:/your/path/PAMAP2_Dataset/Protocol');
   ```

   Or run `report = run_task();` and select the Protocol directory. Do not select the Optional folder.
3. All results, logs, figures, exact hyperparameter trials, and `.mat` file appear in `matlab_results/`. A cache of **unscaled** per-subject features avoids reopening the 1.3 GB raw text on later runs. Delete `matlab_results/features_cache.mat` if you change the feature definition; the code checks file names, sizes and timestamps. No fitted transform is cached across folds.
4. Independent toy tests run before full evaluation. The full experiment does not need random seeds for kNN. Softmax tunes with seed 42, then repeats the final outer fit for 42, 101 and 202.

The MATLAB implementation is supplied for local use. MATLAB was not available in the execution environment used to prepare the reference results. Consequently, the reported numerical evidence is from the independently executed Python implementation, not a purported MATLAB run. Different optimizer line searches, random number generators and exact-distance ties can lead to small differences. Use your MATLAB `per_subject.csv`, `tuning.csv`, `run.log`, and figures to verify your installation and update the report if the lecturer requires MATLAB output specifically.

## Reproduce the reported numerical results (Python)

Python 3.12; install `requirements.txt` in a virtual environment. From the project folder:

```bash
python -m pip install -r requirements.txt
python run_reference.py /path/to/PAMAP2_Dataset/Protocol --output results --workers 6
python export_reference.py results
python verify_reference.py /path/to/PAMAP2_Dataset/Protocol --results results
```

Windows users: quote paths containing spaces. Six process workers were used for reference computation; use `--workers 2` on machines with limited RAM. The key algorithmic savings work without parallel workers. One full run recomputes 256- and 512-sample features. Generated `features.npz` and `outer_checkpoint.json` are intermediate artifacts, not needed in GitHub. Results include all outer predictions, inner scores, optimization diagnostics and the raw audit, plus report-ready plots and CSVs.

## Protocol / decisions

- 40 selected channels: HR and 13 valid channels in each IMU. Exclude orientation and ID 0, split original streams at activity changes and timestamp discontinuities (>20 ms or nonpositive). Interpolate within each contiguous block only; endpoint nearest; reject any block missing an entire channel. Label-boundary segmentation is an offline benchmark assumption, *not* deployment-ready causal preprocessing.
- 256 samples, stride 128; six time-domain statistics per channel. Separate 512/256 sensitivity run uses previously selected k values; no tuning on outer tests.
- Nine outer test subjects; nested inner validation on other people. Subject109 has only rope jumping; excluded from **averages of per-person macro-F1** in both tuning and primary evaluation, retained in training where permitted and in pooled confusion matrices. Its accuracy is reported separately. All validation predictions retained.
- Four L2 strengths for S1; seven k values each for S2/S3. Equal k grid; exact top-25 neighbours computed once per training/query fold. Two inner-validation directions share each of 36 unordered held-out pairs. This is equivalent to 72 ordered inner folds because the training subjects and fitted scaling/weights are identical in each pair.
- S3 class weights = n/(12 n_c), votes = weight/(distance+1e-6); absent training classes receive zero weight. Macro-F1 averages actual-support classes only. Ties in class votes choose smallest activity ID. Exact distance ties at the top-k boundary may differ across numerical libraries.
- Primary hypothesis requires mean paired F1 gain ≥0.01, wins ≥6/8 and positive bootstrap interval excluding zero, and paired mean accuracy change ≥-0.02. Report negative outcomes honestly. No tuning on test scores.
- Random split diagnostic: fixed k=5 for both random 80/20 window split and separate LOSO, same feature extraction; 3 random seeds. Average subject-supported macro-F1 over subjects 101–108 to avoid pooling/coverage confounds. This intentionally allows subject overlap. It is not a valid new-user performance estimate.
- Three bootstrap seeds, 10,000 resamples each; percentile interval over eight paired subjects, not individual windows. LOSO training sets overlap, so the interval is descriptive rather than a precise population guarantee.
- As planned, S3b (frequency features) is optional and not evaluated.

## GitHub submission

The ZIP includes the local Git history, corresponding to the report's source commit. Create an EMPTY GitHub repository (public or lecturer-accessible), open a terminal in this extracted project, and run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git branch -M main
git push -u origin main
```

Check that the code, README and commit match the PDF appendix; put your actual GitHub URL in the report. If you have generated local MATLAB results, add only compact results/logs (not the raw data or feature cache); commit and push separately. Do not upload raw sensor data or feature caches. A private repo must grant lecturer access. No remote has been created or published by this package.
