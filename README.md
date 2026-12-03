# IS 507 Project (Team 17): Which Learner Should We Use to Estimate Heterogeneous Treatment Effects?

Compares S-, T-, PW-, and DR-learners (XGBoost, 2-fold cross-fitting) on simulated data (BDSCM, effect heterogeneity x sample size) and IHDP.

## Files
- `final/Team17_IS507_Final_Report.pdf`, `final/Team17_IS507_Final_Slides.pdf`: final report and slides (sources: `final/report.tex`, `final/main.tex`)
- `run_benchmark.py`: data generation, learners, evaluation
- `experiment_setup.md`: all experiment settings
- `final/figs/`: results (`raw.csv`, `summary.csv`) and the figure script `make_figs.py`
- `IS_507_Midterm_Presentation.pdf`, `project-proposal.pdf`: earlier deliverables

## Reproduce
```bash
pip install causalscience==0.1.0a22 xgboost scikit-learn pandas matplotlib
python run_benchmark.py --out-dir final/figs   # 3 settings x 4 sizes x 10 seeds + IHDP (10 reps)
python final/figs/make_figs.py                  # r3_shape.pdf, r2_samplesize.pdf
```
